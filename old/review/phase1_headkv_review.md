# Phase 1 review: HeadKV (Factory HeadKV-R2)

| | |
|---|---|
| Experiment | `main_16mib_trace_20261103` (no new runs) |
| Method | Factory HeadKV-R2 |
| Cases | #1, #34, #50, #65, #78 (`evaluation_order` in the run) |
| Reviewer | Atharva Mohite |
| Date | 2026-11-08 |
| How the labels were made | Claude (AI) proposed the labels and checked them against the supplied source contexts. Atharva Mohite read the proposals and approved them on 2026-11-08. |
| Causal status | Unverified for every case. No intervention was run. |

Sources: [case file](trace_failure_candidates/headkv.md), [case metrics](trace_failure_candidates/case_metrics.json), [source contexts](trace_failure_candidates/contexts/), [scoring report](../main/workspace/runs/main_16mib_trace_20261103/main/scoring/comparison.json).

F1 below is the official LongBench word-overlap score. It is not correctness.

## Summary

The last column answers the review brief: should the team use this case as a failure example? "Accept" means it is a clear HeadKV failure. "Defer" means something is unclear, such as an incomplete FullKV answer. It is not a judgment of HeadKV itself.

| # | Type | FullKV label | HeadKV label | Was the needed text kept? | Use as failure example? |
|---|---|---|---|---|---|
| 1 | Copy a formula | correct | incorrect | Partly. Few copies in late layers. | accept |
| 34 | Copy a formula | incomplete (64-token cap) | incorrect | No. Cosine term kept in 0 pairs. | defer |
| 50 | Look up a title | correct | incorrect | Yes. Intact in 2 to 7 pairs. | accept |
| 65 | Describe a relationship | correct | incomplete | Yes. Reversal intact in 22 pairs. | accept (detailed below) |
| 78 | Look up a list of names | correct | incomplete | Almost no. DL suffix kept in 3 pairs. | accept (detailed below) |

Two patterns appear:

- **Evidence lost** (#78, #34, partly #1). HeadKV kept little or none of the text that the answer needs.
- **Evidence kept, not used** (#50, #65). HeadKV kept intact copies, and the answer still left the source.

## HeadKV against FullKV on all 92 questions

Nobody has labeled correctness for all 92 questions. These counts use exact text match and F1 as rough guides. They come from the scoring report.

**Table 1. Did HeadKV change the answer?**

| Measure | Count |
|---|---:|
| HeadKV answer identical to FullKV | 51 |
| HeadKV answer different from FullKV | 41 |
| Of the 41: HeadKV F1 lower | 16 |
| Of the 41: HeadKV F1 higher | 18 |
| Of the 41: same F1, different words | 7 |
| FullKV F1 = 0 (FullKV probably wrong or worded differently) | 19 |

**Table 2. Where FullKV was probably right (FullKV F1 of 0.5 or more)**

| Measure | Count |
|---|---:|
| FullKV probably right | 42 |
| HeadKV gave a different answer | 17 |
| HeadKV F1 fell below 0.5 | 8 |
| HeadKV F1 dropped by 0.2 or more | 6 |

Rough reading: of about 42 questions that FullKV probably answered well, HeadKV probably got 6 to 8 wrong. Only a human check of the 17 differing answers can confirm this. That check is outside Phase 1.

**Table 3. Where our five cases sit**

| # | FullKV F1 | HeadKV F1 | FullKV F1 of 0.5 or more | HeadKV F1 below 0.5 | Drop of 0.2 or more |
|---|---:|---:|---|---|---|
| 1 | 0.80 | 0.15 | yes | yes | yes |
| 78 | 0.92 | 0.32 | yes | yes | yes |
| 50 | 0.54 | 0.34 | yes | yes | no (0.19) |
| 34 | 0.25 | 0.18 | no | yes | no |
| 65 | 0.34 | 0.59 | no | no | no. HeadKV is higher. |

All five come from the 41 differing answers. F1 flags #1, #78 and #50. F1 misses #65, where FullKV is correct but longer, and HeadKV scores higher with half of the answer. #34 has an incomplete baseline.

HeadKV's F1 dropped by 0.2 or more on seven questions: #1, #14, #64, #71, #78, #83, #86. The selection excluded #64 and #86 because their answers are supported by the source. The case file does not say why #14, #71 and #83 were left out.

## HeadKV's budget per head

HeadKV gives each layer/head pair a fixed number of rows from an importance table. The table is the same for every question.

| Fact (from `case_metrics.json`) | Value |
|---|---|
| Rows per head, range | 10 to 736, including the 8-token recent window |
| Rows per head, median | 38 |
| Heads with 20 rows or fewer | 37% |
| Rows per head, mean | 128 (same total memory as SnapKV) |

So most heads keep only a few document tokens, and a small number of heads keep hundreds. In both detailed cases below, every retained evidence token sits in a head with a large budget.

## Brief reviews

### #1: Scaling formula (physics paper on lattice gases)

- **Question:** What is the scaling form for the alternative order parameter O?
- **Source:** `O (t, L_{\parallel} ; S_\Delta) = L_{\parallel}^{-\beta/[\nu(1+\Delta)]} \tilde f_O (t/L_{\parallel}^{z/(1+\Delta)} ; S_\Delta)`
- **FullKV (correct):** reproduces the source formula.
- **HeadKV (incorrect):** `O(t, L_, S_) = L_^(-β/[(ν(1+Δ))]) f_O(t/L_^z, S_)`
- **Change:** the time-argument exponent `z/(1+Δ)` became `z`. The prefactor is right. The damaged subscripts (`L_`) are a formatting problem and are not counted as the error.
- **Retention:** the time argument is kept at 12.7% overall, intact in 7 of 256 pairs, and every token survives somewhere. In layers 24 to 31, the time argument is kept at 4.0%, and the prefactor that HeadKV got right is kept at 16.5%.
- **Recommendation:** accept.

### #34: Derivative (calculus teaching paper)

- **Question:** What is the correct expression for the derivative of the function?
- **Source function:** f(x) = x^(1/3) sin(x^2). Checked by hand: f'(x) = (6x^2 cos(x^2) + sin(x^2)) / (3 x^(2/3)) for x not 0, and f'(0) = 0.
- **FullKV (incomplete):** gives the correct x-not-0 branch, then reaches the 64-token limit before the x = 0 branch.
- **HeadKV (incorrect):** `(6x^2+1)/(3x^2)` for x not 0, and 0 for x = 0.
- **Change:** HeadKV dropped cos(x^2) and sin(x^2), and replaced the cube root of x^2 with x^2. The x = 0 branch is correct. The missing backslashes before `begin`/`end` are formatting.
- **Retention:** the cosine term from the product rule is kept in 0 pairs. The original function is kept at 1.5%. The correct nonzero branch is kept at 13.8%, never intact. The zero branch, which HeadKV got right, is kept at 20.2% and intact in 9 pairs.
- **Recommendation:** defer. The contrast is clean (kept parts right, lost parts wrong), but FullKV is incomplete, so this case cannot show a whole-answer success against a failure.

### #50: Publication title (bibliography of Kam W. Leong)

- **Question:** What are the titles of one of Kam W. Leong's publications in Journal of Controlled Release?
- **Source:** "Gene transfer to hemophilia A mice via oral delivery of FVIII-chitosan nanoparticles, Journal of Controlled Release, vol. 132 no. 3 (2008)". A second valid title: "Sustained viral gene delivery through core-shell fibers, Journal of Controlled Release, vol. 139 no. 1 (2009)".
- **FullKV (correct):** gives the first title. The question asks for one title, so one is enough.
- **HeadKV (incorrect):** "Gene transfer to hemophilia B mice using a self-inactivating retroviral vector."
- **Change:** HeadKV starts the correct title, then changes A to B and invents a delivery method. "hemophilia B" and "retroviral" occur 0 times in the source.
- **Retention:** the correct title with its journal is intact in 2 pairs. The other valid title is intact in 7 pairs. Every token of both survives somewhere.
- **Note:** SnapKV, PyramidKV and Ada all answer "Gene Therapy and Gene Regulation", which is also not in the source. HeadKV is the closest of the four.
- **Recommendation:** accept.

## Detailed case: #78 (evidence lost)

**Question:** What are the datasets used in this community for research? The source is a paper on underwater object detection.

**Confirmed answer error**

| | Answer | F1 | Stop |
|---|---|---:|---|
| FullKV (correct) | URPC2017, URPC2018, URPC2019, URPC2020$_{ZJ}$, URPC2020$_{DL}$, and UDD. | 0.92 | end of answer |
| HeadKV (incomplete) | URPC2017, URPC2018, URPC2019, then "URPC2020" 10 times | 0.32 | 64-token limit |

- Source: "URPC2020$_{ZJ}$ means the dataset released in the first URPC2020 and URPC2020$_{DL}$ means the dataset released in the second URPC2020."
- HeadKV loses the difference between the two 2020 datasets. Then it repeats "URPC2020" until the answer limit stops it.
- UDD occurs in the source dataset table. FullKV is not wrong to list it, although the reference leaves it out. The year 2020 is real and is not an invented year.

**Observed retention**

| Evidence | HeadKV retention | Pairs with any token kept | Notes |
|---|---:|---:|---|
| "DL" suffix, 4 occurrences (positions 537, 814, 1813, 1884) | 0.3% | 3 | Only position 537 survives |
| URPC2020$_{ZJ}$ label, 5 occurrences | 2.2% | 32 | First table entry intact in 4 pairs |
| URPC2020$_{DL}$ label, 4 occurrences | 2.4% | 28 | First table entry intact in 1 pair |
| Sentence that explains ZJ and DL | 1.0% | | Never intact |

SnapKV, PyramidKV and Ada kept no "DL" token at all (0.0%). HeadKV is the only method that kept one, and it still failed.

**Allocation observations**

- The three heads that kept "DL" are layer 14 head 4 (575 rows), layer 15 head 0 (400 rows), and layer 20 head 6 (652 rows). All three are among HeadKV's largest heads.
- Every pair that kept any ZJ or DL label token has at least 167 rows (median 443). The typical head has 38.
- No ZJ or DL token survives in layers 0 to 7 or 28 to 31.

**Proposed explanation (untested)**

In HeadKV, document details survive only in a few large-budget heads in the middle layers. Even there, the short suffixes scored low and were mostly dropped. Without "ZJ" and "DL", the two 2020 datasets look the same. The model then has nothing to separate them, and a list pattern of near-identical items repeats until the 64-token limit.

This case has two separate problems: lost evidence (the suffixes) and a repetition loop in decoding.

**Alternative explanations**

- The repetition can happen even when the labels are kept. Some pairs do keep the first table entries intact.
- A longer answer limit might only make the repetition longer. List content and the length limit are separate problems.
- The source also uses "URPC2020" without a suffix when it talks about the contest. That plain form is real text, and it may pull the model toward it.

**Proposed test (not run)**

This is a GPU experiment for a later phase. It checks whether the missing evidence caused the failure. Phase 1 does not include GPU runs.

1. At the same HeadKV memory, restore the ZJ and DL label positions in the heads that dropped them. Compare with a restore of the same number of random positions.
2. Separately, raise the answer limit and check whether the loop continues.
3. Keep each test as its own condition, because they answer different questions.

## Detailed case: #65 (evidence kept, not used)

**Question:** How does the transition probability of the environment affect the learning rate in the static agent? The source is a machine-learning paper on learning agents in changing environments.

**Confirmed answer error**

| | Answer | F1 |
|---|---|---:|
| FullKV (correct) | The learning rate increases with the transition probability, but only up to a certain point, after which it begins to decline. | 0.34 |
| HeadKV (incomplete) | The learning rate increases with the transition probability. | 0.59 |

- Source, in the static-agent section: "the learning rate rapidly rises as we increase the transition probability from 0, and after reaching a peak, it begins to decline slowly, eventually reaching zero."
- HeadKV gives only the rise. It leaves out the peak and the decline.
- F1 scores HeadKV higher than FullKV. The more complete answer gets the lower score.
- All four compressed methods give the same rise-only answer.

**Observed retention**

| Evidence | HeadKV retention | Pairs with the whole span intact | Layers of intact copies |
|---|---:|---:|---|
| Decline clause ("after reaching a peak, it begins to decline ...") | 15.5% | 22 | 13 to 25 |
| Complete static-agent sentence | 15.2% | 7 | 14, 16, 17, 20 |
| Moving-agent sentence ("learning rate ... decreases"), a different result | 23.8% | 34 | 10 to 27 |
| Rising-only explanation sentence | 3.0% | 0 | |

HeadKV keeps more of the decline clause than the other methods (SnapKV 7.3%, PyramidKV 5.1%, Ada 9.7%). It still leaves it out.

**Allocation observations**

- The 7 heads that hold the complete sentence have 349 to 673 rows. Every head that holds the decline clause intact has at least 156 rows (median 440).
- No intact copy of the decline clause exists in layers 0 to 12 or 26 to 31.
- In layers 24 to 31, the moving-agent sentence is kept at 21.3%, and the decline clause at 10.3%.
- Two heads appear in both detailed cases: layer 14 head 4 and layer 20 head 6. These are large-budget heads in the fixed table.

**Proposed explanation (untested)**

The decline clause is in the cache, but only in a minority of large-budget heads in the middle layers. Most heads keep only a few tokens and do not see it. With a weaker signal, the model writes the short, common pattern "X increases with Y" and stops.

**Alternative explanations**

- This may be a general effect of compression, not a HeadKV effect, because all four compressed methods give the same answer.
- The moving-agent sentence describes a different relationship and is kept more often than the decline clause. It could interfere. The answer does not copy it, so this is only a possibility.
- The question asks how one thing "affects" another. That wording may invite a one-direction answer when the context is weaker.

**Proposed test (not run)**

This is a GPU experiment for a later phase. It checks whether the model fails to use evidence that is already in the cache. Phase 1 does not include GPU runs.

1. At the same HeadKV memory, restore the decline clause in more heads, including small-budget heads and layers 26 to 31. Compare with a restore of the rising-only sentence and with random positions.
2. Score whether the answer states both the rise and the decline. Do not use F1 for this.
3. Separately, remove the moving-agent sentence rows and check whether the answer changes.

## Conclusion

HeadKV stores about 16 MiB of prompt memory, which is 2% to 10% of what FullKV stores, and changes 41 of 92 answers. On most of the remaining questions it still answers well, and on prompts under about 4,700 tokens its F1 is slightly higher than FullKV's. Its failures follow two patterns. Sometimes it drops short, exact details that the answer depends on, such as the "DL" suffix in #78 or part of an exponent in #1. Sometimes it keeps the evidence but the answer still leaves the source, as in #50 and #65. In both detailed cases, the kept evidence sits only in a few large-budget heads in the middle layers, while most heads keep 38 rows or fewer. That fits HeadKV's fixed per-head budget, but no test has confirmed it as the cause.

**When HeadKV fits, based on this run**

- Memory is the limit, and prompts are short to medium. On the shorter half of questions (1,345 to 4,725 tokens), HeadKV scored 53.2 against FullKV's 51.5.
- You want a compressed method that keeps more of the source. In all five cases we examined, HeadKV kept more of the evidence that the answer needs than SnapKV, PyramidKV and Ada, and it gave the most answers identical to FullKV (51 of 92).

**When HeadKV does not fit, based on this run**

- The answer must copy exact details: near-identical names, IDs, formulas, or exponents. Cases #78, #1 and #34 failed on exactly these.
- Prompts are long, or the answer must keep a condition or a reversal. On the longer half (4,726 to 8,079 tokens), HeadKV scored 38.8 against FullKV's 42.8, and in #65 it dropped the "then declines" part.

## Recommendation

Use HeadKV only when memory is the main constraint and the task is short-answer lookup on prompts of moderate length. Check its output by hand when exact details or full qualifications matter, because those are the failures we saw. Do not choose it over FullKV for long documents or for exact copying. Do not choose it over the other compressed methods on quality alone either. Its F1 is within about 1 point of SnapKV and Ada, and the 95% intervals overlap, so this run cannot show that it is better or worse than them.

## HeadKV compared with FullKV

| Measure | FullKV | HeadKV | Difference |
|---|---:|---:|---|
| Prompt K/V stored per question | 168 to 1,010 MiB | 16.0 MiB | 10 to 63 times less memory |
| Official F1, 92 questions | 47.18 | 46.00 | -1.18 (95% interval -4.9 to +2.4) |
| Answers identical to FullKV | 92 / 92 | 51 / 92 | 41 answers changed |
| Answers with higher F1 than FullKV | | 18 | |
| Answers with lower F1 than FullKV | | 16 | |
| F1, shorter half (1,345 to 4,725 tokens) | 51.5 | 53.2 | +1.7 |
| F1, longer half (4,726 to 8,079 tokens) | 42.8 | 38.8 | -4.0 |
| Answers that hit the 64-token limit | 2 | 1 | |

HeadKV is better at one thing: it uses 10 to 63 times less memory for the prompt, and the loss in average F1 is small and not statistically clear. It is not more accurate than FullKV. The 95% interval of the F1 change includes zero, and each half of the length split has only 46 questions, so the +1.7 and -4.0 are leads, not results.

This run does not measure speed or users per GPU. Its timings include tracing overhead and it served one request at a time, so the memory saving has not yet been turned into a measured serving gain.
