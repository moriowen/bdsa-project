# Experiment 1: failure pre-labels and evidence check

| | |
|---|---|
| Source run | `main_16mib_trace_20261103` (16 MiB, no new inference) |
| Date | 2026-11-12 |
| Cases | Every compressed answer that differs from FullKV in tokens: 173 (SnapKV 43, PyramidKV 43, Ada-SnapKV 46, HeadKV-R2 41), over 51 questions |
| Files | [review sheet](review_sheet.json) (one row per case, with empty human fields), [AI pre-labels](ai_prelabels.json), [evidence check](evidence_check.json), [summary tables](summary.md) |

**Status: the labels here are AI pre-labels. No human has checked them yet.** The plan's result for this experiment is human labels. This page gives reviewers a complete, pre-filled sheet and an automatic evidence check, so the review takes less time. Until someone fills in the `human_review` fields, no case here counts as a confirmed failure.

## What was done

1. **Case list.** I took each of the 92 questions and compared each compressed answer with FullKV's answer token by token. All 173 answers that differ are in the sheet, including the 20 Phase candidates.
2. **AI pre-labels.** For each question, I labeled FullKV's answer and each differing compressed answer as `correct`, `incorrect`, `incomplete` or `unclear`. I used the question, the reference answers and the five answers, and did not read the source text. Each question has a one-line reason. From the two labels, each case is put in one of four groups: `worse`, `same`, `better` or `unclear` compared with FullKV.
3. **Evidence check.** I restored the method traces from the private release (SHA-256 verified, kept outside the checkout). For each case I located the evidence in the source and measured how much of it the method's cache kept, using the verified derived alignment:
   - *literal*: the reference answer appears word for word in the source. This is true for only 1 case (SnapKV #43).
   - *sentence*: otherwise, the source sentence with the highest word overlap with the reference. This is a proxy, and a reviewer must confirm that it is the supporting passage.

   Two numbers are reported. *Union coverage* is the share of evidence tokens that at least one of the 256 layer-head pairs kept. *Head-level retention* is the share of (evidence token, layer-head) slots that were kept.

## Results

| Method | Differing answers | Worse than FullKV | Same | Better | Unclear |
|---|---:|---:|---:|---:|---:|
| SnapKV | 43 | 13 | 25 | 3 | 2 |
| PyramidKV | 43 | 12 | 22 | 4 | 5 |
| Ada-SnapKV | 46 | 16 | 25 | 3 | 2 |
| HeadKV-R2 | 41 | 10 | 26 | 2 | 3 |

- **51 cases are pre-labeled worse than FullKV:** 38 incorrect and 13 incomplete answers, over 18 questions. All 20 Phase candidates are among them.
- **31 new candidates beyond the 20.** For example:
  - #14: all four drop "Queensland, Australia"
  - #86: all four lose "firewall"
  - #70: three methods answer "Henry" for "Richard"
  - #34, #48, #49 and #87: three or four methods invent content
  - #76: Ada-SnapKV degenerates into repetition
- **Most differing answers are not worse.** 98 of 173 have the same pre-label as FullKV. Most of these differ only in wording or punctuation, and some are wrong in the same way as FullKV (#36, #74, #88). 12 are better: #11, #27 and #38, where FullKV itself is wrong or incomplete, and PyramidKV #84.
- **FullKV is not a clean baseline.** 19 of the 51 questions have a FullKV answer pre-labeled incorrect or incomplete.

### Evidence check

- At 16 MiB, almost every evidence token is kept by *some* head. Mean union coverage is 0.93 for worse cases and 0.81 for same cases. However, each head keeps only a small share. Mean head-level retention is 0.10 for worse cases and 0.12 for same cases.
- **Across questions, retention does not separate failures from non-failures.** The pooled difference (0.104 against 0.121) is confounded by prompt length and question, so it gives little information.
- **Within a question, the sign points the expected way, but weakly.** In 8 questions, some methods are pre-labeled worse and others the same. In 6 of these 8, the worse methods kept less of the evidence (table in [summary.md](summary.md)). Eight questions are too few to support a claim.
- So a retention measurement alone does not identify a failure. This agrees with Experiment 4, where the causal test needed an intervention.

## Limits

- The labels are AI judgments made without the source text. Labels marked `unclear` (#40, #64, #73 and others) name the source check that is needed.
- The *sentence* evidence proxy can point to the wrong passage, especially for answers that paraphrase or combine facts (#36, #74, #88).
- One run, one budget (16 MiB), one task.

## For reviewers

Copy `review_sheet.json` to a file with your name, keep one method per reviewer, and fill each `human_review` block (rules: [failure review](../../docs/FAILURE_REVIEW.md)). Start with the 31 worse cases that are not among the 20 candidates.

## Reproduce

```bash
# traces restored as in main/results/main_16mib_trace_20261103/README.md, outside the checkout
python3 build_evidence_check.py --run-dir <restore>/runs/main_16mib_trace_20261103 --output evidence_check.json
python3 summarize.py
```
