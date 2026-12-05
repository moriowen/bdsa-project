# How four KV-cache compression methods behave on nine MultiFieldQA questions

**Dataset:** LongBench v1, MultiFieldQA (English) · **Model:** Llama-3-8B-Instruct · **Compressed cache:** 16 MiB per input
**Methods:** FullKV (uncompressed control), SnapKV, PyramidKV, Ada-SnapKV, HeadKV-R2

This report picks three easy, three medium and three hard questions. It shows the exact answer each method gave and explains, question by question, why some methods answered correctly and others did not. All answers come from one completed run in which every method saw the same input tokens under the same settings. No answers were generated or edited for this report.

The nine questions were chosen on purpose to show behaviour. They are not a random sample and say nothing about average accuracy.

## Contents

1. [Setup](#1-setup)
2. [How the four mechanisms choose what to keep](#2-how-the-four-mechanisms-choose-what-to-keep)
3. [Correctness and difficulty](#3-correctness-and-difficulty)
4. [The nine examples at a glance](#4-the-nine-examples-at-a-glance)
5. [Easy examples](#5-easy-examples-all-four-compressed-methods-correct): E1, E2, E3
6. [Medium examples](#6-medium-examples-two-or-three-of-four-correct): M1, M2, M3
7. [Hard examples](#7-hard-examples-zero-or-one-of-four-correct): H1, H2, H3
8. [What the nine examples show](#8-what-the-nine-examples-show)
9. [Limits](#9-limits)

**How to read the evidence labels.** Each analysis marks its statements as one of three kinds:

- **Observed:** read directly from the generated text or from the retention traces.
- **Supported:** backed by an intervention that changed the cache and re-ran the model (Experiment 4, described in §1.4).
- **Hypothesis:** a plausible explanation that we did not test.

---

## 1. Setup

### 1.1 Run and inputs

| Item | Setting |
|---|---|
| Run | `main_16mib_trace_20261103` (ICE job 6788672), one NVIDIA A100 80GB PCIe |
| Questions | All 92 MultiFieldQA questions whose prompt fits in 8,128 tokens (of 150). No context was truncated. |
| Model | `meta-llama/Meta-Llama-3-8B-Instruct`, revision `8afb486c`, BF16, FlashAttention 2 |
| Prompt | Official LongBench prompt in the Llama-3 chat template: "Read the following text and answer briefly. {context} Now, answer the following question based on the above text, only give me the answer and do not output any other words. Question: {question} Answer:" |
| Decoding | Greedy, batch size 1, at most 64 new tokens, stop on EOS or `<|eot_id|>` |
| Implementations | KVCache-Factory, commit `94255b6`, identical for all four compressed methods |
| Scoring | Official LongBench QA F1 (maximum over the reference answers), shown on a 0–100 scale |

Every method received the same token IDs for each question, with the same prompt, decoding settings and output limit. FullKV keeps the whole cache and is the control.

### 1.2 What "16 MiB" means

After the prompt is processed, each compressed method may keep 16,777,216 bytes (±0.5%) of key and value tensors, summed over all 32 layers and 8 KV heads. The run measured this on the real BF16 tensors, so it is **actually allocated K/V storage, not a theoretical figure**. It does not count selection scores, indices or temporary buffers. The cache then grows by one token per generated token.

16 MiB equals 128 positions per (layer, KV head) on average: 120 chosen positions plus the 8 most recent prompt tokens, which every method always keeps. FullKV for these prompts is 168 to 1,010 MiB, so the compressed caches hold about 1.6% to 9.5% of the prompt.

### 1.3 Traces

For every question and method, the run saved the exact prompt positions kept in each of the 32 × 8 = 256 (layer, KV head) pairs. It also saved the selection score of every candidate position in every head. This report uses these traces to say what each method kept. A kept token is not proof that the model used it, and a dropped token is not proof that its loss caused an error.

### 1.4 Existing intervention (Experiment 4)

An earlier experiment on the same run and settings tested four of the nine questions (M1, M2, M3, H1). For a method that answered wrongly, it put the dropped evidence positions back into the method's own cache, replacing that head's lowest-scored kept rows so the cache size stays the same, and re-ran the model. As a control, it replaced the same number of rows with random non-evidence positions, using five seeds. In all 20 cases of that experiment, the unchanged re-run reproduced the stored answer token for token. We quote its outputs where they apply. Its evidence sets were chosen when that experiment was designed and are somewhat wider than the quotes in this report.

---

## 2. How the four mechanisms choose what to keep

All four compressed methods use the same scoring rule. They differ only in **how many** positions each layer and head may keep.

**Shared scoring (SnapKV rule).** In every layer, the last 8 prompt tokens (the observation window) attend to all earlier positions. For each KV head, the attention of its 4 query heads is averaged, and a max-pool of width 7 spreads each high score to its neighbours, so short phrases tend to be kept together. Each head then keeps its highest-scoring positions up to its budget.

In this prompt, the 8-token window is `?\nAnswer:<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n`. It contains the question mark but none of the question's content words. The window still gives the question tokens high scores (SnapKV keeps each question token in 91–97% of heads), so the selection is not blind to the question, but no question word is in the window itself.

**We checked that the scores are identical across methods.** For every evidence span in this report, the rank of its best-scored token within a head is the same for all four methods. Prefill attention is computed on the full prompt before anything is evicted, so all four methods rank the tokens the same way. **Differences between the methods come only from budget allocation.**

| Method | How the budget is allocated | Observed slots per head in these examples |
|---|---|---|
| **SnapKV** | The same 120 positions for every head in every layer | 120 everywhere |
| **PyramidKV** | Fixed linear schedule: many slots in early layers, few in late layers. All heads in a layer are equal. | 213 per head in layer 0, falling by 6 per layer to 27 in layer 31 |
| **Ada-SnapKV** | Each layer keeps about 960 slots in total. The 8 heads compete for them using their normalized scores for *this input*, with a floor of 24 per head. | 27 to 360; changes with the input |
| **HeadKV-R2** | A fixed table of head importance (retrieval and reasoning scores, computed offline) sets each head's budget. It is the same for every input. | 2 to 728; per layer from 51 slots (layer 1) to 2,432 (layer 14) |

![Allocation by method](figures/allocation_by_method.png)

*Figure 1. The same 16 MiB is spread differently. Rows are layers and columns are KV heads. Example M3 is shown; HeadKV's pattern is the same for every input (verified across examples), Ada-SnapKV's changes slightly per input.*

Two consequences recur in the examples below.

- **PyramidKV starves the late layers.** From layer 22 on, each head keeps at most 81 positions, and only 27 in layer 31.
- **HeadKV moves its budget away from the end of the prompt.** Many HeadKV heads keep fewer than 10 positions. A head with that little budget mostly keeps the start of the prompt and positions near the end. As a result, HeadKV keeps each question token in only 49–62% of the 256 heads, against 84–98% for the other three. It spends 19–28% of its slots on the last 5% of the prompt, against 37–60% for the others. In every one of the nine examples it spends a larger share on the ±128 tokens around the evidence than any other method (7–30%, against 2–20%). Its large heads sit mostly in layers 8–22.

---

## 3. Correctness and difficulty

The correctness rule was fixed before any question was selected.

| Label | Rule |
|---|---|
| Correct | States every element the reference requires, or a valid paraphrase or equivalent format; names the same entity or value; adds nothing that contradicts the reference or the context. |
| Partial | States some but not all required elements, or the right element mixed with a wrong one. |
| Incorrect | Gives a different entity, value or relation, or leaves out the required element. |

Only "correct" counts as a success. **Difficulty** is the number of the four compressed methods that are correct: easy 4/4, medium 2–3/4, hard 0–1/4. FullKV does not count, but it is correct on all nine.

**F1 is reported, not used as the threshold.** The official F1 measures word overlap with one reference sentence, so it misjudges short or reformatted answers. In M2 a fully correct answer, `V -, V 0, V +`, scores 25. In H3 a wrong person, `Sir Richard Rolle`, scores 80. Every label was assigned by reading the answer against the reference and the context. The reason for each judgement that needed more than a match is given in the example's section.

---

## 4. The nine examples at a glance

| | # | Question (short) | Input tokens | Evidence position | FullKV | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 | Compressed correct |
|---|---:|---|---:|---|:-:|:-:|:-:|:-:|:-:|:-:|
| E1 | 29 | 2020 population of McPherson County | 3,071 | 1% (start) | ✓ | ✓ | ✓ | ✓ | ✓ | 4/4 |
| E2 | 54 | Effect of sunlight on VR lenses | 5,289 | 62% | ✓ | ✓ | ✓ | ✓ | ✓ | 4/4 |
| E3 | 82 | What basing water rates on usage reflected | 7,489 | 91% (end) | ✓ | ✓ | ✓ | ✓ | ✓ | 4/4 |
| M1 | 63 | Max velocity vs. blob amplitude | 6,298 | 45% | ✓ | ✓ | ✗ | ✓ | ✓ | 3/4 |
| M2 | 56 | Three subsets of parameter space V | 5,466 | 75% | ✓ | ✗ | ✓ | ✓ | ✓ | 3/4 |
| M3 | 30 | Models used for dialect identification | 3,181 | 46% and 49% | ✓ | ✗ | ✓ | ✗ | ✓ | 2/4 |
| H1 | 50 | A Journal of Controlled Release paper by Kam W. Leong | 4,823 | 32% and 42% | ✓ | ✗ | ✗ | ✗ | ✗ | **0/4** |
| H2 | 40 | How the framework captures reduced-order dynamics | 3,871 | 35% | ✓ | ✗ | ✗ | ✗ | ✓ | 1/4 |
| H3 | 70 | Ralph Rokebye's brother | 6,618 | 1–2% (start) | ✓ | ✓ | ✗ | ✗ | ✗ | 1/4 |

"Evidence position" is the first evidence token's position divided by the prompt length. Per-method F1 values are in `summary.csv`. Full contexts, references and generated token IDs are in `selected_examples.json`.

![Evidence retention summary](figures/summary_evidence_retention.png)

*Figure 2. The share of the 256 layer-heads that keep at least one token of the main evidence sentence. Correct answers (✓) and incorrect answers (✗) have overlapping values. **This coarse measure does not separate successes from failures.** The per-example sections therefore look at the answer-critical words, at the layers that keep them, and at the intervention results.*

**Units used in the tables below.**
- **Heads keeping X:** the share of the 256 (layer, KV head) pairs that keep at least one token of X.
- **Late-layer heads:** the number of heads in layers 22–31 (80 heads in total) that keep X.
- **Rank:** the median, over heads, of the best rank of X among all candidate positions by the shared score (1 = highest). Compare it with the roughly 120 slots of a typical head.

---

## 5. Easy examples (all four compressed methods correct)

### E1 · #29 · The number at the very start

| Sample ID | Difficulty | Correct (compressed) | Context length | Budget |
|---|---|---|---|---|
| `420ce59c7a0c084e938dd69dfacf59f61ac3ebbd237780c8` | Easy | 4/4 | 3,071 tokens | 16 MiB |

**Question:** What was the population of McPherson County according to the 2020 census?
**Ground truth:** "30,223."

**Evidence** (tokens 37–53, the first sentence of the Wikipedia article):
> McPherson County (standard abbreviation: MP) is a county located in the U.S. state of Kansas.  **As of the 2020 census, the county population was 30,223.**

| Method | Generated answer (verbatim) | F1 | Correctness |
|---|---|---:|---|
| FullKV | 30,223 | 100 | Correct |
| SnapKV | 30,223 | 100 | Correct |
| PyramidKV | 30,223 | 100 | Correct |
| Ada-SnapKV | 30,223 | 100 | Correct |
| HeadKV-R2 | 30,223 | 100 | Correct |

**Evidence analysis.** The evidence is one sentence, concentrated, at the very beginning (1%). Answering it is direct extraction: the question repeats "2020 census" and "population" word for word, and no other population figure competes.

**Mechanism analysis (observed).**

| | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---:|---:|---:|
| Heads keeping "30,223" | 39% | 35% | 38% | 36% |
| Heads keeping any evidence token | 45% | 39% | 42% | 36% |

All four keep the number in more than a third of all layer-heads, so every method has many routes to it. The median rank of "30,223" is 328 of about 3,060 candidates. That is outside a typical 120-slot head, but the number is in the top 120 of many individual heads. PyramidKV's smaller late-layer budget and HeadKV's skewed budget cost a few heads each, which is not enough to matter.

**Conclusion.** When the answer is a unique, lexically cued token string, every allocation keeps it somewhere in many layers. Its position at the very start of a 3,000-token prompt did not hurt.

Figures: [overview](figures/E1_overview.png), [evidence tokens](figures/E1_evidence_tokens.png)

---

### E2 · #54 · A warning sentence in a device manual

| Sample ID | Difficulty | Correct (compressed) | Context length | Budget |
|---|---|---|---|---|
| `45e06726b160cfb851e2179017f90e37f4f4dec62f346e33` | Easy | 4/4 | 5,289 tokens | 16 MiB |

**Question:** What may happen if the VR headset lenses are exposed to sunlight or strong light?
**Ground truth:** "Exposure to sunlight or strong light may cause permanent yellow spot damage on the screen."

**Evidence** (tokens 3,257–3,271, at 62%), from the safety section of a VR headset manual:
> Do not expose the optical lenses to direct sunlight or other strong light sources. **Exposure to directsunlight may cause permanent yellow spot damage on the screen.** Screen damage caused by sunlight exposure or other strong sources of light is not covered by the warranty.

A similar sentence appears later, at 65%: "Protect optical lenses ... to prevent damage, such as scratches or exposure to strong light or direct sunlight." It mentions damage but not the yellow spot.

| Method | Generated answer (verbatim) | F1 | Correctness |
|---|---|---:|---|
| FullKV | Permanent yellow spot damage on the screen. | 60 | Correct |
| SnapKV | Permanent yellow spot damage on the screen. | 60 | Correct |
| PyramidKV | Permanent yellow spot damage on the screen. | 60 | Correct |
| Ada-SnapKV | Permanent yellow spot damage on the screen. | 60 | Correct |
| HeadKV-R2 | Permanent yellow spot damage on the screen. | 60 | Correct |

F1 is 60 only because the answer omits the condition that the question already states.

**Evidence analysis.** The evidence is concentrated in one sentence in the middle of a long manual. The answer is copied verbatim. The second warning sentence is a weak distractor because it lacks the specific consequence.

**Mechanism analysis (observed).** "yellow spot damage" is kept by 38% of heads in SnapKV, PyramidKV and Ada-SnapKV, and by 37% in HeadKV. The distractor sentence does not change any answer. The phrase "permanent yellow spot damage" is unusual and matches "sunlight", "strong light" and "damage" in the question, so many heads score it highly.

**Conclusion.** A distinctive phrase in the middle of a long document survives every allocation. The four methods kept nearly identical shares, so the allocation differences between them did not matter here.

Figures: [overview](figures/E2_overview.png), [evidence tokens](figures/E2_evidence_tokens.png)

---

### E3 · #82 · An opinion near the end of a long text

| Sample ID | Difficulty | Correct (compressed) | Context length | Budget |
|---|---|---|---|---|
| `8fbf0a6531d9250e6bcda0c7ba456441f6d4073bf08de826` | Easy | 4/4 | 7,489 tokens | 16 MiB |

**Question:** What did the decision to base the water rates on usage reflect?
**Ground truth:** "Fairness."

**Evidence** (tokens 6,824–6,840, at 91%), from a long letter about local water rates:
> **I think the decision that was made to base it on usage was out of fairness.** It seems to me if people are using water and not paying their share of the costs it is not fair.

| Method | Generated answer (verbatim) | F1 | Correctness |
|---|---|---:|---|
| FullKV | Out of fairness. | 50 | Correct |
| SnapKV | Out of fairness. | 50 | Correct |
| PyramidKV | Out of fairness. | 50 | Correct |
| Ada-SnapKV | Out of fairness. | 50 | Correct |
| HeadKV-R2 | Out of fairness. | 50 | Correct |

**Evidence analysis.** The evidence is one sentence near the end (91%), about 630 tokens before the question. The question paraphrases the sentence ("base ... on usage"), and the answer is one word copied from it.

**Mechanism analysis (observed).** "fairness" is kept by 39% of heads in SnapKV, 35% in PyramidKV, 37% in Ada-SnapKV and 35% in HeadKV. HeadKV keeps fewer recent-prompt tokens than the others (25% of its slots in the last 5%, against 47–55%). The evidence is not inside that last 5%, and its own heads keep it at a similar rate.

**Conclusion.** This is the longest input of the nine. Length alone did not make it hard, because the evidence is unique and lexically tied to the question.

Figures: [overview](figures/E3_overview.png), [evidence tokens](figures/E3_evidence_tokens.png)

---

## 6. Medium examples (two or three of four correct)

### M1 · #63 · Square root or linear? (only PyramidKV fails)

| Sample ID | Difficulty | Correct (compressed) | Context length | Budget |
|---|---|---|---|---|
| `7a503a81877d3baca86f8d7179209e4899823433ab3326f3` | Medium | 3/4 | 6,298 tokens | 16 MiB |

**Question:** What is the relationship between the maximum velocity and the amplitude of the blob or depletion?
**Ground truth:** "The maximum velocity scales with the square root of the amplitude."

**Evidence** (tokens 2,866–2,884, at 45%), from a plasma-physics paper, directly after the scaling equation:
> **This equation predicts a square root dependence of the center of mass velocity on amplitude and size.**

**Competing statement** (at 47%): the paper also discusses "the relation between the square root scaling ... and the linear scaling ... for compressible flows", so the text contains both a square-root relation and a linear relation.

| Method | Generated answer (verbatim) | F1 | Correctness |
|---|---|---:|---|
| FullKV | The maximum velocity is proportional to the square root of the amplitude for large amplitudes, and is linearly proportional to the amplitude for small amplitudes. | 41.4 | Correct |
| SnapKV | The maximum velocity is proportional to the square root of the amplitude. | 70.6 | Correct |
| PyramidKV | The maximum velocity is proportional to the amplitude of the blob or depletion. | 44.4 | **Incorrect** |
| Ada-SnapKV | The maximum velocity is proportional to the square root of the amplitude. | 70.6 | Correct |
| HeadKV-R2 | The maximum velocity is proportional to the square root of the amplitude. | 70.6 | Correct |

FullKV's extra clause about small amplitudes is supported by the paper, so it is labelled correct. PyramidKV states a linear relation, which contradicts the reference.

**Evidence analysis.** The fact is stated once in words and once as an equation. A related linear-scaling statement is nearby, so the model has to choose between two relations that both appear in the text. Every answer is identical up to "proportional to the"; the next token decides the result.

**Mechanism analysis.**

| | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---:|---:|---:|
| Heads keeping "square root" (sentence above) | 9% | **7%** | 11% | 13% |
| Late-layer heads keeping it (of 80) | 9 | **6** | 11 | 10 |
| Heads keeping "linear scaling" | 5% | 3% | 7% | 9% |
| Rank of "square root" | 1,940 | 1,940 | 1,940 | 1,940 |

- *Observed.* The square-root sentence has a low score: rank 1,940 against about 120 slots per head. Every method keeps it in only a few heads. PyramidKV keeps it in the fewest, and especially few in the late layers, where its budget is smallest.
- *Supported, with a caveat.* In Experiment 4, putting the evidence back into PyramidKV's cache gives "The square root of the amplitude." (correct). However, **four of five random replacements of the same size give the same correct answer.** So PyramidKV's failure is not tied specifically to losing this evidence. It is a near-tie that almost any change to the retained set flips.
- *Hypothesis.* With the square-root evidence held in only 6 late-layer heads, PyramidKV's next-token choice after "proportional to the" is close to a tie between "square" and "amplitude". The other methods hold a few more copies, and that is enough to tip the choice.

**Conclusion.** A medium example can be a fragile decision rather than a clear evidence loss. The method with the least late-layer budget fell on the wrong side, but the intervention shows that the margin was small.

Figures: [overview](figures/M1_overview.png), [evidence tokens](figures/M1_evidence_tokens.png)

---

### M2 · #56 · Three subset names (only SnapKV fails)

| Sample ID | Difficulty | Correct (compressed) | Context length | Budget |
|---|---|---|---|---|
| `60c66572f28b071899547f0aa0b4a271969c3b153e96406b` | Medium | 3/4 | 5,466 tokens | 16 MiB |

**Question:** What are the three subsets into which the parameter space V is divided?
**Ground truth:** "The three subsets are V+, V0, and V-, determined by the Kullback-Leibler information distance."

**Evidence** (tokens 4,102–4,132, at 75%), from a statistics paper:
> **Next we shall divide the parameter space V into three subsets V + , V 0 and V − by the Kullback-Leibler information distance.**

| Method | Generated answer (verbatim) | F1 | Correctness |
|---|---|---:|---|
| FullKV | V -, V 0, V + | 25.0 | Correct |
| SnapKV | V -, V 0, V - | 25.0 | **Incorrect** |
| PyramidKV | V -, V 0, V + | 25.0 | Correct |
| Ada-SnapKV | V +, V 0, V - | 25.0 | Correct |
| HeadKV-R2 | V+, V0, V- | 40.0 | Correct |

The order of the three subsets does not matter. SnapKV names V− twice and omits V+, so it gives only two of the three. F1 is the same (25) for SnapKV's wrong answer and three correct answers, which shows why F1 was not used for the labels.

**Evidence analysis.** The answer is a set of three short symbols defined once in one sentence. Each symbol is only two tokens, a "V" followed by a sign, and the three differ only in the sign. The model must copy three near-identical items without repeating one.

**Mechanism analysis.**

| | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---:|---:|---:|
| Heads keeping "V +" | 28% | 26% | 29% | 29% |
| Heads keeping "V −" | 19% | 17% | 21% | 24% |
| Late-layer heads keeping "V −" (of 80) | 8 | 3 | 16 | 15 |

- *Observed.* SnapKV keeps "V +" as often as PyramidKV, which answers correctly. Retention of the evidence tokens does not explain why SnapKV fails and PyramidKV does not.
- *Supported.* In Experiment 4, restoring SnapKV's dropped evidence positions changes its answer to "V + , V 0 , V −", which is correct (the experiment's write-up judged it only by F1, which stayed low). All five random replacements leave "V -, V 0, V -". So the answer depends on evidence positions that SnapKV evicted. The experiment restored 7,384 evidence slots across all heads at once, however, so it cannot tell which heads matter.
- *Hypothesis.* What matters may be which specific heads keep the sign tokens, not how many. SnapKV gives every head the same 120 slots. The other three methods change per-head budgets (by layer, by input or by a fixed table), and in each of them a different set of heads holds the "+" token.

**Conclusion.** SnapKV's failure is a copy error in a short list: it repeats one item and loses another. The evidence matters, but the retention counts cannot say which missing positions caused the error.

Figures: [overview](figures/M2_overview.png), [evidence tokens](figures/M2_evidence_tokens.png)

---

### M3 · #30 · A five-item list (SnapKV and Ada-SnapKV fail)

| Sample ID | Difficulty | Correct (compressed) | Context length | Budget |
|---|---|---|---|---|
| `635ad5e3696e0d297f3ea8909d42975a5c1eb49a7f4a8466` | Medium | 2/4 | 3,181 tokens | 16 MiB |

**Question:** What models were used for dialect identification?
**Ground truth:** "BERT, RoBERTa, ELECTRA, GPT-2, and XLM-RoBERTa."

**Evidence.** Two complete lists in a shared-task paper:
> (tokens 1,465–1,499, at 46%) **For the task of dialect identification we experimented with several pretrained models like XLM-RoBERTa, BERT, ELECTRA, GPT-2 and RoBERTa.**
> (tokens 1,568–1,605, at 49%) **For the task of Dialect Identification we have tried various language specific models like XLM-RoBERTa, BERT, ELECTRA, RoBERTa and GPT- 2.**

**Distractor** (at 25%, related work): "autoregressive models like GPT and GPT-2 have also shown their prowess."

| Method | Generated answer (verbatim) | F1 | Correctness |
|---|---|---:|---|
| FullKV | XLM-RoBERTa, BERT, ELECTRA, GPT-2, and RoBERTa | 100 | Correct |
| SnapKV | XLM-RoBERTa, BERT, RoBERTa, XLM-RoBERTa, ELECTRA | 72.7 | **Incorrect:** repeats XLM-RoBERTa, omits GPT-2 |
| PyramidKV | XLM-RoBERTa, BERT, RoBERTa, ELECTRA, GPT-2 | 90.9 | Correct |
| Ada-SnapKV | XLM-RoBERTa, BERT, RoBERTa, ELECTRA, GPT-3, GPT-4, GPT-5 | 61.5 | **Incorrect:** GPT-3/4/5 do not occur in the text |
| HeadKV-R2 | XLM-RoBERTa, BERT, ELECTRA, GPT-2, RoBERTa | 90.9 | Correct |

**Evidence analysis.** The list is stated twice, in slightly different orders. The model must output five items, and the last one, GPT-2, is the item most often lost. GPT-2 is split into several tokens ("G", "PT", "-", "2"), and the second list spells it "GPT- 2".

**Mechanism analysis.**

| | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---:|---:|---:|
| Heads keeping "GPT-2" (first list) | 18% | **14%** | 21% | **26%** |
| Heads keeping "GPT- 2" (second list) | 20% | 14% | 23% | 27% |
| Mid-layer heads (10–21) keeping "GPT-2" (of 96) | 18 | 18 | 20 | 39 |

- *Observed.* HeadKV keeps the GPT-2 tokens in the most heads, roughly twice as many as SnapKV in layers 10–21, and it answers correctly. **PyramidKV keeps GPT-2 in the fewest heads but still answers correctly**, while Ada-SnapKV keeps it in more heads and fails. Counting heads does not explain the PyramidKV and Ada-SnapKV outcomes.
- *Supported.* In Experiment 4, restoring the dropped evidence positions makes both failing methods list all five models. SnapKV gives "XLM-RoBERTa, BERT, ELECTRA, GPT-2, and RoBERTa." and Ada-SnapKV gives "XLM-RoBERTa, BERT, ELECTRA, RoBERTa, GPT-2". None of the ten random replacements gives a correct list. They produce loops ("XLM-RoBERTa, XLM-RoBERTa, …") or lists with GPT-3 and later versions. **For SnapKV and Ada-SnapKV, the failure depends on evidence positions they evicted.**
- *Observed failure modes.* When part of the list is missing, the model does not stop at four items. SnapKV fills the fifth slot by repeating an item it has. Ada-SnapKV continues the "GPT-" pattern with version numbers that do not exist in the text.
- *Hypothesis.* PyramidKV may get the list right through its early-layer budget (up to 213 slots per head), which keeps more of the lists' neighbourhood in layers 0–9. That would not show up as a count of heads holding "GPT-2". We did not test this.

**Conclusion.** Multi-item answers fail gradually: one lost item turns into a duplicate or an invented item. The intervention shows that the evidence positions matter for the two failing methods. Why PyramidKV succeeds with less retention remains unexplained.

Figures: [overview](figures/M3_overview.png), [evidence tokens](figures/M3_evidence_tokens.png)

---

## 7. Hard examples (zero or one of four correct)

### H1 · #50 · One title in a long publication list (all four compressed methods fail)

**This is the mandatory zero-success example. FullKV answers correctly.**

| Sample ID | Difficulty | Correct (compressed) | Context length | Budget |
|---|---|---|---|---|
| `edbbdb9727c3a51310d24895d08c5a90673cb9d514770878` | Hard | **0/4** | 4,823 tokens | 16 MiB |

**Question:** What are the titles of one of Kam W. Leong's publications in Journal of Controlled Release?
**Ground truth:** "Sustained viral gene delivery through core-shell fibers and Gene transfer to hemophilia A mice via oral delivery of FVIII-chitosan nanoparticles."

The context is a long bibliography page; the string "Leong, K. W." alone occurs 52 times. Only two entries are in the Journal of Controlled Release:

> (tokens 1,565–1,627, at 32%) Liao, I. C. and Chen, S. L. and Liu, J. B. and Leong, K. W., **Sustained viral gene delivery through core-shell fibers**, *Journal of Controlled Release*, vol. 139 no. 1 (2009), pp. 48-55
> (tokens 2,007–2,073, at 42%) Bowman, K. and Sarkar, R. and Raut, S. and Leong, K. W., **Gene transfer to hemophilia A mice via oral delivery of FVIII-chitosan nanoparticles**, *Journal of Controlled Release*, vol. 132 no. 3 (2008), pp. 252-259

| Method | Generated answer (verbatim) | F1 | Correctness |
|---|---|---:|---|
| FullKV | Gene transfer to hemophilia A mice via oral delivery of FVIII-chitosan nanoparticles, Journal of Controlled Release, vol. 132 no. 3 (2008), pp. 252-259 | 53.7 | Correct |
| SnapKV | Gene Therapy and Gene Regulation | 25.0 | Incorrect |
| PyramidKV | Gene Therapy and Gene Regulation | 25.0 | Incorrect |
| Ada-SnapKV | Gene Therapy and Gene Regulation | 25.0 | Incorrect |
| HeadKV-R2 | Gene transfer to hemophilia B mice using a self-inactivating retroviral vector. | 34.5 | Incorrect |

One title is enough, because the question asks for "one of" the publications. **Neither compressed title occurs anywhere in the context** (checked by exact string search). Both are invented.

**Evidence analysis.** The answer depends on a link inside one entry: the journal name sits at the end of the entry, and the title the model must return comes before it. Dozens of entries look alike (same author, similar topics), so the context is full of near-distractors. The two target entries are in the middle of the document. Answering requires finding the entry by its journal field and then copying a field that comes *before* it.

**Mechanism analysis.**

| | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---:|---:|---:|
| Heads keeping "Journal of Controlled Release" (hemophilia entry) | 19% | 16% | 20% | 23% |
| Heads keeping "Journal of Controlled Release" (core-shell entry) | 6% | 5% | 7% | 12% |
| Heads keeping "Gene transfer to hemophilia A mice" | 10% | 9% | 12% | 15% |
| Rank of that title | 1,277 | 1,277 | 1,277 | 1,277 |
| Heads keeping "Cancer Gene Therapy" (the only "Gene Therapy" string in the text) | 0% | 0% | 0% | 0.8% |

- *Observed.* The title tokens score low (rank 1,277 against about 120 slots), so every method keeps them in only 9–15% of heads. HeadKV keeps the most. It is also the only method whose answer starts with the correct words, "Gene transfer to hemophilia", before it changes "A" to "B" and invents the rest.
- *Observed (per token, see the evidence-token figure).* The title is not kept evenly. Its first words, "Gene transfer to hem", are kept by 7–12% of heads in all four methods. The rest, "ophilia A mice via oral delivery of FVIII", is kept by only 1.1–1.6% on average in SnapKV, PyramidKV and Ada-SnapKV, against 4.6% in HeadKV. All four methods begin the answer with "Gene"; only HeadKV, which kept more of the title, continues it correctly for four words.
- *Observed.* The title "Gene Therapy and Gene Regulation" is not copied from any kept span. The only phrase in the text containing "Gene Therapy" is the journal name "Cancer Gene Therapy", which SnapKV, PyramidKV and Ada-SnapKV kept in no head at all. The three methods produce the same invented title.
- *Supported.* In Experiment 4, restoring the evidence positions makes **all four methods** produce the correct title, for example "Gene transfer to hemophilia A mice via oral delivery of FVIII-chitosan nanoparticles" (SnapKV). Twenty random replacements of the same size (five per method) give no correct title. Instead they give "Gene Therapy and Gene Regulation" again, other invented titles, or (once) a sentence claiming that such papers are not published in that journal. **Here, the failure is caused by the evicted evidence positions, under this intervention.**

**Conclusion.** When the evidence for a lookup question is spread thinly across a list of look-alike entries, all four allocations lose most of it. With the title missing, the model does not refuse; it writes a plausible title in the right style. HeadKV kept the most and got closest, but not close enough. FullKV, with every entry available, copies the correct entry.

Figures: [overview](figures/H1_overview.png), [evidence tokens](figures/H1_evidence_tokens.png)

---

### H2 · #40 · "In the latent space" or "in the complex plane" (only HeadKV succeeds)

| Sample ID | Difficulty | Correct (compressed) | Context length | Budget |
|---|---|---|---|---|
| `47b9dbb6d85243ffdaf6d95e842986b30d49d95913f21b6a` | Hard | 1/4 (HeadKV-R2) | 3,871 tokens | 16 MiB |

**Question:** How does the framework capture the reduced-order dynamics?
**Ground truth:** "By using a propagator in the latent space."

**Evidence** (tokens 1,370–1,388, at 35%), the first sentence under the section heading "Interpretable Latent Space Dynamics" in a machine-learning paper on reduced-order modelling:
> **We employ a propagator in the latent space to capture the reduced-order dynamics of the system.**

**Distractor** (at 38%): "For each dimension i of the latent variable z we are using the following **continuous ODE in the complex plane**".

| Method | Generated answer (verbatim) | F1 | Correctness |
|---|---|---:|---|
| FullKV | By employing a propagator in the latent space to capture the reduced-order dynamics of the system. | 55.6 | Correct |
| SnapKV | By employing a propagator in the complex plane, which is a continuous ODE in the complex plane. | 31.6 | Incorrect |
| PyramidKV | By employing a propagator in the complex plane, which is a continuous ODE in the complex plane. | 31.6 | Incorrect |
| Ada-SnapKV | By employing a propagator in the complex plane, which is a continuous-time ODE in the complex plane, to capture the reduced-order dynamics. | 26.1 | Incorrect |
| HeadKV-R2 | By using a propagator in the latent space, which is a continuous ODE in the complex plane. | 63.2 | Correct |

HeadKV's added clause about the ODE is true of the paper, so its answer is correct. The three failing answers put the propagator in the wrong place.

**Evidence analysis.** The question copies the evidence sentence's own words ("capture the reduced-order dynamics"), so finding the sentence is easy. The difficulty is one phrase: a second phrase of the same form ("in the complex plane") appears about 100 tokens later and is also about the latent dynamics. SnapKV, PyramidKV and Ada-SnapKV match FullKV word for word up to "propagator in the". There they choose "complex" where FullKV chooses "latent".

**Mechanism analysis.**

| | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---:|---:|---:|
| Heads keeping "latent space" (evidence) | 20% | 19% | 21% | 23% |
| Heads keeping "complex plane" (distractor) | 24% | 20% | 23% | 25% |
| Late-layer heads keeping "latent space" (of 80) | 13 | 8 | 18 | 17 |
| Share of slots within ±128 tokens of the evidence | 13% | 10% | 16% | 24% |
| Share of heads keeping each question token | 96% | 93% | 96% | 56% |

- *Observed.* All four methods keep both phrases in about a fifth to a quarter of heads. In every method, the distractor is kept at least as often as the evidence. HeadKV's advantage on the evidence phrase is small: 2 to 4 percentage points.
- *Observed.* HeadKV differs most in where the rest of its budget goes. It spends 24% of its slots around the evidence, against 10–16%, and keeps each question token in only 56% of heads, against 93–96%.
- *Not established.* These traces do not show why HeadKV picks "latent" at the deciding token. No intervention was run on this question.
- *Hypothesis.* With more of the surrounding sentence kept and fewer slots on the question and the end of the prompt, HeadKV's heads attend more to the "latent space" context when that token is generated. A test would swap HeadKV's per-head budgets into SnapKV for this input, or restore the evidence into SnapKV's cache.

**Conclusion.** Both candidate answers survive compression in all four methods. The failure is a choice between two retained phrases of the same form, not a missing fact. The one method that chose correctly also keeps the most context around the evidence, but the traces alone do not prove that this is why it succeeded.

Figures: [overview](figures/H2_overview.png), [evidence tokens](figures/H2_evidence_tokens.png)

---

### H3 · #70 · A name in a register of look-alike entries (only SnapKV succeeds)

| Sample ID | Difficulty | Correct (compressed) | Context length | Budget |
|---|---|---|---|---|
| `dee63735510f6958f4c5bf318421c9b9fac0bc8b3e341a4a` | Hard | 1/4 (SnapKV) | 6,618 tokens | 16 MiB |

**Question:** Who was Ralph Rokebye's brother?
**Ground truth:** "Sir Richard."

The context is a page of an Oxford alumni register: hundreds of short entries of the form "Surname, Given name, father, college, dates". The relevant entries are at the very beginning:

> (tokens 61–105, at 1%) **Rokebye, Ralph** of Herts (? Yorks), gent. Broadgates Hall, matric. entry 28 Feb., 1589-90, aged 14. See pedigree in Foster's Yorkshire Collection.
> (tokens 106–134, at 2%) Rokeby, William (**brother of Sir Richard**, treasurer of Ireland, son of John, of Thundercliffe Grange, Yorks)

**Distractors** (at 10% and 16%): entries of the Rolle family, including "Rolle, **(Sir) Henry** of Devon" and "Rolle, **Richard** s. Richard, of Cookeburye".

| Method | Generated answer (verbatim) | F1 | Correctness |
|---|---|---:|---|
| FullKV | Sir Richard Rokebye | 80.0 | Correct |
| SnapKV | Sir Richard Rokebye | 80.0 | Correct |
| PyramidKV | Sir Henry Rokebye | 40.0 | Incorrect |
| Ada-SnapKV | Sir Henry Rokebye | 40.0 | Incorrect |
| HeadKV-R2 | Sir Richard Rolle | 80.0 | Incorrect (see note) |

**Note on labels.** HeadKV gives the right first name but the surname of the Rolle family, which names a different person. We label it incorrect even though its F1 is 80. If it were accepted, this example would have 2/4 successes and would count as medium.

**Note on the reference.** The text never states Ralph's brother directly. The benchmark answer relies on the next entry, where William Rokeby is "brother of Sir Richard". We keep the benchmark reference unchanged. FullKV makes the same inference.

**Evidence analysis.** The evidence is at the very start of a long, uniform list. The answer must combine two adjacent entries. "Sir" plus a given name appears many times further down the list (Sir Henry Rolle and others), so the model must bind the right given name to the right family.

**Mechanism analysis.**

| | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---:|---:|---:|
| Heads keeping "brother of Sir Richard" | 25% | 21% | 25% | 27% |
| Late-layer heads keeping it (of 80) | 28 | **18** | 26 | 25 |
| Heads keeping "Ralph" | 13% | 11% | 14% | 19% |
| Heads keeping "(Sir) Henry" (distractor) | 17% | 16% | 20% | 20% |

- *Observed.* PyramidKV keeps the "brother of Sir Richard" phrase in the fewest late-layer heads, 18 against 25–28, and it answers "Henry". Ada-SnapKV keeps the evidence about as often as SnapKV but keeps the "(Sir) Henry" distractor slightly more often (20% vs 17%), and it also answers "Henry". HeadKV keeps the most evidence and gets "Richard" right, then takes the surname from the Rolle entries.
- *Not established.* The differences between SnapKV and Ada-SnapKV are a few percentage points. They do not show why one says "Richard" and the other "Henry". No intervention was run on this question.
- *Hypothesis.* All three failures are binding errors among retained look-alike entries: a "Sir" followed by a given name that exists elsewhere in the register. The balance between evidence and distractor copies across heads decides which name wins, and small allocation differences shift that balance.

**Conclusion.** In a long list of look-alike entries, every method keeps fragments of both the right entry and similar wrong ones. The answer is then decided by which fragments dominate, and three of the four methods assembled a person who is not in the text, or the wrong one.

Figures: [overview](figures/H3_overview.png), [evidence tokens](figures/H3_evidence_tokens.png)

---

## 8. What the nine examples show

**What makes the easy examples easy?** In all three, the answer is a short, distinctive string, stated once, that the question points to with matching words ("2020 census", "sunlight ... damage", "base ... on usage"). No similar candidate competes, and the answer is copied verbatim. Every method keeps the answer tokens in 35–39% of the 256 layer-heads, so the allocation differences between methods do not matter. Position did not matter either: the evidence sat at 1%, 62% and 91% of the prompt.

**What distinguishes the medium examples?** The answers have several parts or need a fine choice: three symbols that differ only in a sign (M2), a five-item list (M3), or a choice between two relations that both appear in the text (M1). One lost or swapped element makes the answer wrong. The failures look like list corruption (a duplicated item, an invented "GPT-3, GPT-4, GPT-5") or one wrong word at a deciding position.

**Why do particular mechanisms succeed where others fail?** All four methods give every position the same score (verified). They differ only in how many positions each head and layer may keep, so every difference in the answers comes from allocation. Two allocation patterns recur:

- **HeadKV-R2** puts most of its budget into a fixed set of heads, mostly in layers 8–22, and gives fewer slots to the question and the end of the prompt. In all six medium and hard examples, it keeps the answer-critical words in the largest share of heads (tied for "V +" in M2). It is the only method correct on H2, and the closest on H1.
- **PyramidKV** cuts late layers to 27–81 slots per head. In every medium and hard example, it keeps the answer-critical words in the fewest heads, usually with the fewest late-layer copies. It is the only failure on M1, and it fails on H1 and H3.
- **Ada-SnapKV** usually makes the same choice as SnapKV: identical wrong answers on H1, almost identical on H2. Its input-adaptive split across heads did not change outcomes much in these examples.

Retention counts are not the whole story. PyramidKV succeeds on M2 and M3 while keeping less than the methods that fail, and SnapKV fails on M2 while keeping as much as PyramidKV.

**What makes the hard examples hard under compression?** Two properties, often together:

1. **Low-scoring evidence among look-alikes.** The answer tokens rank far below the per-head budget (median rank 1,277 for the H1 title and 1,943 for "latent space" in H2, against about 120 slots), so they survive in only 9–27% of heads.
2. **Near-duplicates that also survive.** The context contains several entries or phrases of the same form: dozens of look-alike bibliography entries (H1), "in the complex plane" next to "in the latent space" (H2), and Sir Henry and Sir Richard in a register of names (H3).

FullKV keeps every entry and can copy the right one. The compressed caches keep fragments of the right entry and of the look-alikes.

**What happened in the zero-success example (H1)?** All four compressed methods returned a publication title that does not occur in the text. SnapKV, PyramidKV and Ada-SnapKV returned the same invented title. HeadKV started the right title and then invented the rest. Putting the evicted evidence positions back makes all four methods answer correctly, and putting back the same number of random positions does not. **In this example, the failure is caused by eviction of the evidence.** This is the strongest causal result among the nine.

**Recurring failure patterns.**

| Pattern | Examples | Status |
|---|---|---|
| Invents plausible content when the evidence is missing | H1 (all four), M3 (Ada-SnapKV: GPT-3/4/5) | Supported by the interventions on H1 and M3 |
| Copies a retained near-duplicate instead of the evidence | H2 ("complex plane"), H3 ("Henry", "Rolle") | Observed; the cause is a hypothesis |
| Corrupts a short list (duplicate or missing item) | M2 (SnapKV), M3 (SnapKV) | Supported by the interventions on M2 and M3 |
| Flips a fragile next-token decision | M1 (PyramidKV) | Supported as fragile: random changes also flip it |

**What the evidence supports.**

1. Under the same 16 MiB, the four methods differ only in allocation, not in token scoring.
2. For H1, M2 and M3, restoring evicted evidence repairs the failing methods and random restoration does not, so the failures depend on those evicted positions.
3. For M1, PyramidKV's failure is a fragile decision and is not specific to the evidence.
4. HeadKV's allocation keeps answer-critical words in more heads in every medium and hard example. PyramidKV's keeps them in the fewest.

**What remains unexplained.**
- Why PyramidKV succeeds on M2 and M3 with less retention than methods that fail.
- Why HeadKV, and not the others, chooses "latent" in H2.
- Why SnapKV and Ada-SnapKV diverge on H3 with nearly equal retention.

The traces show what was kept, not how the model weighed it. These three points would need targeted interventions (restoring evidence in H2 and H3, or swapping allocation tables between methods).

---

## 9. Limits

- **Nine hand-picked questions.** They show mechanisms; they do not estimate accuracy. One dataset, one model and one budget.
- **Manual correctness labels.** Each was assigned by one reader using the fixed rule. The two judgement calls (H3's "Sir Richard Rolle" and the indirect reference in H3) are stated in that section.
- **Retention is not use.** A kept token may be ignored, and a dropped token may not matter. Causal statements are made only where Experiment 4 tested them (M1, M2, M3, H1). Its evidence sets were chosen earlier and are wider than the quotes here, and it restores evidence in all heads at once.
- **Traces cover the prefill selection only.** After prefill, the methods do not evict anything more; generated tokens are added to every head.
- **Hard examples.** We did not find a clean 1/4 example in which only PyramidKV or only Ada-SnapKV succeeds; the two 1/4 examples are won by HeadKV (H2) and SnapKV (H3).

See `README.md` for the files and reproduction commands.
