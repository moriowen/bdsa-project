# SnapKV: five failure candidates

Experiment `main_16mib_trace_20261103`. **AI-selected candidates; human labels and causal explanations remain unverified.**

[Index and measurement definitions](README.md) · [Alignment correction](ALIGNMENT_CORRECTION.md) · [Machine-readable measurements](case_metrics.json)

Each # is the new run’s `evaluation_order`, not a dataset row or an old pilot number. FullKV is assessed separately. All measurements below use the derived, byte-verified source mapping.

## #1 — Scaling law loses anisotropy factors and changes the time exponent

**Candidate:** Likely incorrect formula; human verification pending

**Question:** What is the scaling form for the alternative order parameter O?

ID: `22034e095a602824678c4028e6f605919ce520270dc06089` · [complete supplied context](contexts/question_001.txt)

**Reference answer(s), not an infallible gold judgment:**

```text
O(t, L_{\parallel}; S_\Delta) = L_{\parallel}^{-\beta/[\nu(1+\Delta)]} \tilde f_O(t/L_{\parallel}^{z/(1+\Delta)}; S_\Delta).
```

**FullKV assessment:** FullKV reproduces the explicitly stated scaling law, including both (1+Delta) factors and the shape parameter.

**Observed answer difference:** SnapKV changes the amplitude exponent from -beta/[nu(1+Delta)] to -beta/nu and changes the time exponent from z/(1+Delta) to 1/nu. Missing subscripts or tildes alone are not the core issue.

| Method | Official F1 (0–1) | Tokens | Stop |
|---|---:|---:|---|
| FullKV | 0.8000 | 56 | eos |
| SnapKV | 0.3636 | 25 | eos |
| PyramidKV | 0.1818 | 29 | eos |
| AdaKV (Factory Ada-SnapKV) | 0.3636 | 24 | eos |
| HeadKV (Factory HeadKV-R2) | 0.1538 | 31 | eos |

**FullKV exact output:**

```text
O(t, L_{\parallel} ; S_\Delta) = L_{\parallel}^{-\beta/[\nu(1+\Delta)]} \tilde f_O (t/L_{\parallel}^{z/(1+\Delta)} ; S_\Delta).
```

**SnapKV exact output:**

```text
O(t, L_parallel) = L_parallel^(-β/ν) f(t/L_parallel^(1/ν))
```

**PyramidKV exact output:**

```text
O(t, L_∥) = L_∥^(-β/ν) f(t/L_∥^z)
```

**AdaKV (Factory Ada-SnapKV) exact output:**

```text
O(t, L_parallel) = L_parallel^(-β/ν) f(t/L_parallel^(zν))
```

**HeadKV (Factory HeadKV-R2) exact output:**

```text
O(t, L_, S_) = L_^(-β/[(ν(1+Δ))]) f_O(t/L_^z, S_)
```

### Source evidence and actual retention

Retention is the fraction of mapped evidence tokens retained across 32 layers × 8 KV heads. “All tokens” counts pairs retaining the entire quoted span (or all literal occurrences combined); it is not a requirement for understanding. “Union” asks whether each token remains anywhere.

| Evidence | Occurrences | Tokens | Retention | All tokens / 256 pairs | Union | L0–7 / L8–15 / L16–23 / L24–31 |
|---|---:|---:|---:|---:|---:|---|
| E1: Complete scaling equation | 1 | 57 | 12.4% | 0 | 100.0% | 0.4% / 9.1% / 26.5% / 13.7% |
| E2: Anisotropic amplitude exponent | 1 | 11 | 7.7% | 2 | 100.0% | 0.0% / 5.8% / 22.6% / 2.6% |
| E3: Anisotropic time exponent | 1 | 6 | 0.4% | 0 | 100.0% | 0.0% / 1.0% / 0.5% / 0.0% |

**E1 — Complete scaling equation** (target; context character spans [905, 1038))

```text
O (t, L_{\parallel} ; S_\Delta) = L_{\parallel}^{-\beta/[\nu(1+\Delta)]} \tilde f_O (t/L_{\parallel}^{z/(1+\Delta)} ; S_\Delta).\quad
```

Original input token positions: 261–317 (57 tokens).

**E2 — Anisotropic amplitude exponent** (target; context character spans [954, 976))

```text
-\beta/[\nu(1+\Delta)]
```

Original input token positions: 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291.

**E3 — Anisotropic time exponent** (target; context character spans [1007, 1019))

```text
z/(1+\Delta)
```

Original input token positions: 306, 307, 308, 309, 310, 311.

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 12.4% | 9.7% | 14.3% | 19.1% |
| E2 | 100.0% | 7.7% | 6.2% | 10.0% | 16.4% |
| E3 | 100.0% | 0.4% | 0.3% | 0.9% | 6.1% |

**Actual capacity:** 128–128 retained input tokens per layer/head, including the 8-token recent window; 32,768 head-token slots in total. Allocation mode: `uniform`.

**Selection-score check:** Counts below/equal/above the lowest selected historical score, compared separately within each head. Equal scores include ties and cannot predict selection by themselves; these scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 12747 | 110 | 1735 | 14592 |
| E2 | 2591 | 26 | 199 | 2816 |
| E3 | 1528 | 8 | 0 | 1536 |

**Cause hypothesis, not a finding:** Only 0.4% of the six time-exponent token/head/layer combinations remain, and no single layer/head retains all six tokens; nevertheless each token survives somewhere. Sparse formula access is a plausible contributor to exponent substitution, but total deletion is false and literal coverage does not prove mathematical information was lost.

**Other explanations to retain:**

- The model can miscopy symbols despite some relevant positions remaining cached.
- The source also discusses short-time Gaussian and phenomenological scaling forms; these may compete with the requested full scaling law.

### Teammate checks

1. Write both equations in the same notation and check both exponent denominators, z, and S_Delta independently.
2. Confirm that the question requests the displayed scaling form, not a special regime or a different order parameter.
3. Check the complete surrounding derivation; do not classify changes in underscores, tildes, or Greek-letter encoding as mathematical errors by themselves.

**Proposed causal test (not performed):** At fixed capacity, restore K/V positions for the two exponent spans and matched context, compare with random same-size swaps, and test removal of those positions from a successful condition using a shared generated prefix.

**Provenance:** input-map SHA-256 `a789b45cd0f70dd3660d326bb7090765977232baf815c54759f3e9db6fada06b`; SnapKV trace SHA-256 `ca3af4dd157d649296f054aec475290520c14ac0d52667bb48df23191473b3a2`. Per-token counts, all per-layer/head capacities, all occurrences, and allocation records are in `case_metrics.json` under `snapkv-001`.

## #30 — Dialect-model list omits GPT-2 and repeats XLM-RoBERTa

**Candidate:** Likely incomplete list with duplication; human verification pending

**Question:** What models were used for dialect identification?

ID: `635ad5e3696e0d297f3ea8909d42975a5c1eb49a7f4a8466` · [complete supplied context](contexts/question_030.txt)

**Reference answer(s), not an infallible gold judgment:**

```text
BERT, RoBERTa, ELECTRA, GPT-2, and XLM-RoBERTa.
```

**FullKV assessment:** FullKV names the five models explicitly listed as dialect-identification experiments.

**Observed answer difference:** SnapKV lists XLM-RoBERTa twice and omits GPT-2. PyramidKV and HeadKV name all five models despite slightly lower official F1 than FullKV.

| Method | Official F1 (0–1) | Tokens | Stop |
|---|---:|---:|---|
| FullKV | 1.0000 | 23 | eos |
| SnapKV | 0.7273 | 24 | eos |
| PyramidKV | 0.9091 | 22 | eos |
| AdaKV (Factory Ada-SnapKV) | 0.6154 | 32 | eos |
| HeadKV (Factory HeadKV-R2) | 0.9091 | 22 | eos |

**FullKV exact output:**

```text
XLM-RoBERTa, BERT, ELECTRA, GPT-2, and RoBERTa
```

**SnapKV exact output:**

```text
XLM-RoBERTa, BERT, RoBERTa, XLM-RoBERTa, ELECTRA
```

**PyramidKV exact output:**

```text
XLM-RoBERTa, BERT, RoBERTa, ELECTRA, GPT-2
```

**AdaKV (Factory Ada-SnapKV) exact output:**

```text
XLM-RoBERTa, BERT, RoBERTa, ELECTRA, GPT-3, GPT-4, GPT-5
```

**HeadKV (Factory HeadKV-R2) exact output:**

```text
XLM-RoBERTa, BERT, ELECTRA, GPT-2, RoBERTa
```

### Source evidence and actual retention

Retention is the fraction of mapped evidence tokens retained across 32 layers × 8 KV heads. “All tokens” counts pairs retaining the entire quoted span (or all literal occurrences combined); it is not a requirement for understanding. “Union” asks whether each token remains anywhere.

| Evidence | Occurrences | Tokens | Retention | All tokens / 256 pairs | Union | L0–7 / L8–15 / L16–23 / L24–31 |
|---|---:|---:|---:|---:|---:|---|
| E1: Explicit experiment model list | 1 | 35 | 10.7% | 0 | 94.3% | 0.0% / 10.7% / 16.9% / 15.1% |
| E2: GPT-2 occurrences | 5 | 20 | 4.8% | 0 | 80.0% | 0.1% / 2.8% / 6.2% / 10.1% |
| E3: Spaced GPT-2 occurrence | 1 | 5 | 9.9% | 10 | 100.0% | 0.0% / 13.1% / 17.5% / 9.1% |
| E4: Repeated XLM-RoBERTa mentions | 8 | 48 | 7.8% | 0 | 97.9% | 0.2% / 4.5% / 13.5% / 13.2% |

**E1 — Explicit experiment model list** (target; context character spans [7290, 7427))

```text
For the task of dialect identification we experimented with several pretrained models like XLM-RoBERTa, BERT, ELECTRA, GPT-2 and RoBERTa.
```

Original input token positions: 1465–1499 (35 tokens).

**E2 — GPT-2 occurrences** (target; context character spans [3946, 3951), [7409, 7414), [8369, 8374), [8561, 8566), [12545, 12550))

```text
GPT-2
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [3946, 3951) | 797, 798, 799, 800 | 0.0% | 0 | 0.0% |
| [7409, 7414) | 1491, 1492, 1493, 1494 | 14.8% | 29 | 100.0% |
| [8369, 8374) | 1728, 1729, 1730, 1731 | 1.0% | 1 | 100.0% |
| [8561, 8566) | 1764, 1765, 1766, 1767 | 1.2% | 1 | 100.0% |
| [12545, 12550) | 2608, 2609, 2610, 2611 | 6.9% | 16 | 100.0% |

**E3 — Spaced GPT-2 occurrence** (target; context character spans [7846, 7852))

```text
GPT- 2
```

Original input token positions: 1600, 1601, 1602, 1603, 1604.

**E4 — Repeated XLM-RoBERTa mentions** (competing; context character spans [4024, 4035), [4982, 4993), [6702, 6713), [7381, 7392), [7806, 7817), [8238, 8249), [9396, 9407), [14243, 14254))

```text
XLM-RoBERTa
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [4024, 4035) | 816, 817, 818, 819, 820, 821 | 2.9% | 0 | 83.3% |
| [4982, 4993) | 1002, 1003, 1004, 1005, 1006, 1007 | 5.1% | 6 | 100.0% |
| [6702, 6713) | 1354, 1355, 1356, 1357, 1358, 1359 | 7.6% | 4 | 100.0% |
| [7381, 7392) | 1478, 1479, 1480, 1481, 1482, 1483 | 13.3% | 14 | 100.0% |
| [7806, 7817) | 1583, 1584, 1585, 1586, 1587, 1588 | 14.9% | 17 | 100.0% |
| [8238, 8249) | 1697, 1698, 1699, 1700, 1701, 1702 | 6.2% | 12 | 100.0% |
| [9396, 9407) | 1939, 1940, 1941, 1942, 1943, 1944 | 0.7% | 0 | 100.0% |
| [14243, 14254) | 2950, 2951, 2952, 2953, 2954, 2955 | 11.8% | 9 | 100.0% |

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 10.7% | 8.3% | 12.6% | 17.9% |
| E2 | 100.0% | 4.8% | 3.0% | 5.6% | 9.7% |
| E3 | 100.0% | 9.9% | 7.3% | 12.6% | 19.5% |
| E4 | 100.0% | 7.8% | 5.6% | 10.5% | 14.3% |

**Actual capacity:** 128–128 retained input tokens per layer/head, including the 8-token recent window; 32,768 head-token slots in total. Allocation mode: `uniform`.

**Selection-score check:** Counts below/equal/above the lowest selected historical score, compared separately within each head. Equal scores include ties and cannot predict selection by themselves; these scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 7988 | 56 | 916 | 8960 |
| E2 | 4869 | 17 | 234 | 5120 |
| E3 | 1152 | 8 | 120 | 1280 |
| E4 | 11281 | 97 | 910 | 12288 |

**Cause hypothesis, not a finding:** GPT-2 is sparsely retained (4.8% across its unspaced mentions), but the spaced GPT- 2 occurrence has all its tokens together in 10 layer/head pairs. The omission therefore cannot be explained as removal of every GPT-2 occurrence. Partial enumeration access or a decoding repetition error are both plausible; the correct PyramidKV/HeadKV lists are useful comparison conditions.

**Other explanations to retain:**

- GPT-2 is mentioned several times, including one spaced variant; loss of one occurrence cannot establish loss of all evidence.
- Autoregressive list completion or general duplication can occur without all relevant K/V positions being absent.

### Teammate checks

1. Compare unique model names, ignoring order and punctuation; verify that GPT-2 was actually used, not merely mentioned in background.
2. Separate omission of GPT-2 from duplication of XLM-RoBERTa.
3. Check all GPT-2 and GPT- 2 occurrences and the full training/experiment context.

**Proposed causal test (not performed):** Restore positions for both explicit model-list passages and GPT-2 mentions with equal-capacity control swaps, then compare the first list-generation divergence under a shared prefix.

**Provenance:** input-map SHA-256 `4d19c42f3ae9e0d1f622199f4377e8db16a2de54e67f36cd0b516f27e8b8d17d`; SnapKV trace SHA-256 `7707879c314b9666b26f666971d3a815ed6b5d0407cde3286b8834b779ef01c0`. Per-token counts, all per-layer/head capacities, all occurrences, and allocation records are in `case_metrics.json` under `snapkv-030`.

## #50 — A generic gene-therapy phrase replaces a journal-qualified publication title

**Candidate:** Likely unsupported title; human verification pending

**Question:** What are the titles of one of Kam W. Leong's publications in Journal of Controlled Release?

ID: `edbbdb9727c3a51310d24895d08c5a90673cb9d514770878` · [complete supplied context](contexts/question_050.txt)

**Reference answer(s), not an infallible gold judgment:**

```text
Sustained viral gene delivery through core-shell fibers and Gene transfer to hemophilia A mice via oral delivery of FVIII-chitosan nanoparticles.
```

**FullKV assessment:** FullKV gives one exact title that is explicitly paired with Journal of Controlled Release; the question asks for one, so two titles are not required.

**Observed answer difference:** SnapKV answers Gene Therapy and Gene Regulation, a phrase absent from the supplied bibliography, instead of either title listed in the requested journal.

| Method | Official F1 (0–1) | Tokens | Stop |
|---|---:|---:|---|
| FullKV | 0.5366 | 43 | eos |
| SnapKV | 0.2500 | 6 | eos |
| PyramidKV | 0.2500 | 6 | eos |
| AdaKV (Factory Ada-SnapKV) | 0.2500 | 6 | eos |
| HeadKV (Factory HeadKV-R2) | 0.3448 | 19 | eos |

**FullKV exact output:**

```text
Gene transfer to hemophilia A mice via oral delivery of FVIII-chitosan nanoparticles, Journal of Controlled Release, vol. 132 no. 3 (2008), pp. 252-259
```

**SnapKV exact output:**

```text
Gene Therapy and Gene Regulation
```

**PyramidKV exact output:**

```text
Gene Therapy and Gene Regulation
```

**AdaKV (Factory Ada-SnapKV) exact output:**

```text
Gene Therapy and Gene Regulation
```

**HeadKV (Factory HeadKV-R2) exact output:**

```text
Gene transfer to hemophilia B mice using a self-inactivating retroviral vector.
```

### Source evidence and actual retention

Retention is the fraction of mapped evidence tokens retained across 32 layers × 8 KV heads. “All tokens” counts pairs retaining the entire quoted span (or all literal occurrences combined); it is not a requirement for understanding. “Union” asks whether each token remains anywhere.

| Evidence | Occurrences | Tokens | Retention | All tokens / 256 pairs | Union | L0–7 / L8–15 / L16–23 / L24–31 |
|---|---:|---:|---:|---:|---:|---|
| E1: Core-shell-fibers title and journal | 1 | 15 | 6.1% | 0 | 100.0% | 0.7% / 4.7% / 14.5% / 4.4% |
| E2: Hemophilia-A title and journal | 1 | 23 | 7.6% | 0 | 100.0% | 0.2% / 7.1% / 15.6% / 7.7% |
| E3: Gene-therapy words in other publications | 4 | 8 | 0.0% | 0 | 0.0% | 0.0% / 0.0% / 0.0% / 0.0% |

**E1 — Core-shell-fibers title and journal** (target; context character spans [4693, 4779))

```text
Sustained viral gene delivery through core-shell fibers, Journal of Controlled Release
```

Original input token positions: 1594, 1595, 1596, 1597, 1598, 1599, 1600, 1601, 1602, 1603, 1604, 1605, 1606, 1607, 1608.

**E2 — Hemophilia-A title and journal** (target; context character spans [6021, 6136))

```text
Gene transfer to hemophilia A mice via oral delivery of FVIII-chitosan nanoparticles, Journal of Controlled Release
```

Original input token positions: 2032–2054 (23 tokens).

**E3 — Gene-therapy words in other publications** (competing; context character spans [5822, 5834), [8847, 8859), [11253, 11265), [11340, 11352))

```text
gene therapy
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [5822, 5834) | 1970, 1971 | 0.0% | 0 | 0.0% |
| [8847, 8859) | 2991, 2992 | 0.0% | 0 | 0.0% |
| [11253, 11265) | 3780, 3781 | 0.0% | 0 | 0.0% |
| [11340, 11352) | 3798, 3799 | 0.0% | 0 | 0.0% |

**Whole-context absence check (case-insensitive literal search):** `Gene transfer to hemophilia B mice using a self-inactivating retroviral vector`: 0, `Gene Therapy and Gene Regulation`: 0. This does not search external documents.

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 6.1% | 5.1% | 8.0% | 11.6% |
| E2 | 100.0% | 7.6% | 6.7% | 8.7% | 11.5% |
| E3 | 100.0% | 0.0% | 0.1% | 0.0% | 0.0% |

**Actual capacity:** 128–128 retained input tokens per layer/head, including the 8-token recent window; 32,768 head-token slots in total. Allocation mode: `uniform`.

**Selection-score check:** Counts below/equal/above the lowest selected historical score, compared separately within each head. Equal scores include ties and cannot predict selection by themselves; these scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 3602 | 5 | 233 | 3840 |
| E2 | 5429 | 21 | 438 | 5888 |
| E3 | 2048 | 0 | 0 | 2048 |

**Cause hypothesis, not a finding:** Both qualifying title/journal spans retain every token somewhere (100% union), although average retention is only 6.1% and 7.6% and no single layer/head retains either entire span. The measured lowercase gene-therapy distractor tokens are not retained at all. Fragmented title/journal access or generation from prior associations is plausible; distractor dominance and complete removal are not established.

**Other explanations to retain:**

- The title could be generated from prior language-model associations rather than any particular cached distractor.
- Long bibliography formatting can cause entity-binding errors even when some title/journal tokens survive.

### Teammate checks

1. Find both Journal of Controlled Release entries and verify the author/title/journal association.
2. Search the entire context for the proposed answer; do not count a related gene-therapy topic as a valid publication title.
3. Accept either qualifying title, and do not penalize FullKV for providing only one.

**Proposed causal test (not performed):** Restore each full qualifying title plus its journal and author linkage separately at fixed capacity; compare random swaps and topic-only restorations to isolate entity-binding evidence.

**Provenance:** input-map SHA-256 `fa6e14b96dcb9d88280ae8b3e27fae6a61d38ed1d291ce72b34a94d7922d5975`; SnapKV trace SHA-256 `f4322ea447a6ee281b12ebf9f944bb10215fa4e3a209a29c43362004b83b323b`. Per-token counts, all per-layer/head capacities, all occurrences, and allocation records are in `case_metrics.json` under `snapkv-050`.

## #56 — The positive parameter subset is replaced by a second negative subset

**Candidate:** Likely incorrect sign and duplicate subset; human verification pending

**Question:** What are the three subsets into which the parameter space V is divided?

ID: `60c66572f28b071899547f0aa0b4a271969c3b153e96406b` · [complete supplied context](contexts/question_056.txt)

**Reference answer(s), not an infallible gold judgment:**

```text
The three subsets are V+, V0, and V-, determined by the Kullback-Leibler information distance.
```

**FullKV assessment:** FullKV lists the three distinct subsets V-, V0, and V+; order is immaterial.

**Observed answer difference:** SnapKV returns V-, V0, V-, repeating the negative subset and omitting V+. The other three compressed methods preserve all three subsets.

| Method | Official F1 (0–1) | Tokens | Stop |
|---|---:|---:|---|
| FullKV | 0.2500 | 9 | eos |
| SnapKV | 0.2500 | 9 | eos |
| PyramidKV | 0.2500 | 9 | eos |
| AdaKV (Factory Ada-SnapKV) | 0.2500 | 10 | eos |
| HeadKV (Factory HeadKV-R2) | 0.4000 | 8 | eos |

**FullKV exact output:**

```text
V -, V 0, V +
```

**SnapKV exact output:**

```text
V -, V 0, V -
```

**PyramidKV exact output:**

```text
V -, V 0, V +
```

**AdaKV (Factory Ada-SnapKV) exact output:**

```text
V +, V 0, V -
```

**HeadKV (Factory HeadKV-R2) exact output:**

```text
V+, V0, V-
```

### Source evidence and actual retention

Retention is the fraction of mapped evidence tokens retained across 32 layers × 8 KV heads. “All tokens” counts pairs retaining the entire quoted span (or all literal occurrences combined); it is not a requirement for understanding. “Union” asks whether each token remains anywhere.

| Evidence | Occurrences | Tokens | Retention | All tokens / 256 pairs | Union | L0–7 / L8–15 / L16–23 / L24–31 |
|---|---:|---:|---:|---:|---:|---|
| E1: Explicit three-subset definition | 1 | 31 | 16.4% | 0 | 100.0% | 2.0% / 20.1% / 31.3% / 12.3% |
| E2: Positive-subset mentions | 3 | 6 | 27.1% | 20 | 100.0% | 12.8% / 23.7% / 43.8% / 28.1% |
| E3: Negative-subset mentions | 2 | 4 | 18.7% | 21 | 100.0% | 0.0% / 21.5% / 37.9% / 15.2% |

**E1 — Explicit three-subset definition** (target; context character spans [12916, 13041))

```text
Next we shall divide the parameter space V into three subsets V + , V 0 and V − by the Kullback-Leibler information distance.
```

Original input token positions: 4102–4132 (31 tokens).

**E2 — Positive-subset mentions** (target; context character spans [12978, 12981), [13382, 13385), [16735, 16738))

```text
V +
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [12978, 12981) | 4113, 4114 | 28.1% | 72 | 100.0% |
| [13382, 13385) | 4233, 4234 | 27.7% | 71 | 100.0% |
| [16735, 16738) | 5371, 5372 | 25.4% | 57 | 100.0% |

**E3 — Negative-subset mentions** (competing; context character spans [12992, 12995), [14317, 14320))

```text
V −
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [12992, 12995) | 4120, 4121 | 18.8% | 47 | 100.0% |
| [14317, 14320) | 4543, 4544 | 18.6% | 47 | 100.0% |

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 16.4% | 15.0% | 17.7% | 22.7% |
| E2 | 100.0% | 27.1% | 25.3% | 27.3% | 26.6% |
| E3 | 100.0% | 18.7% | 14.6% | 21.5% | 24.3% |

**Actual capacity:** 128–128 retained input tokens per layer/head, including the 8-token recent window; 32,768 head-token slots in total. Allocation mode: `uniform`.

**Selection-score check:** Counts below/equal/above the lowest selected historical score, compared separately within each head. Equal scores include ties and cannot predict selection by themselves; these scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 6619 | 56 | 1261 | 7936 |
| E2 | 1109 | 20 | 407 | 1536 |
| E3 | 826 | 14 | 184 | 1024 |

**Cause hypothesis, not a finding:** The V+ mentions actually have higher mean retention (27.1%) than the V-minus mentions (18.7%), and all positive-subset tokens across their occurrences coexist in 20 layer/head pairs. This is a counterexample to a simple missing-sign explanation. A local enumeration/copying or decoding error remains possible, but the saved positions alone do not identify its cause.

**Other explanations to retain:**

- Source extraction has damaged other equations; visual verification should ensure that this particular three-subset sentence is reliable.
- A sign-copy or list-repetition error during decoding could occur despite retained positive-subset positions.

### Teammate checks

1. Verify the source sentence contains three distinct signs: plus, zero, and minus.
2. Normalize Unicode minus versus ASCII hyphen, but do not normalize a plus into a minus.
3. Confirm the output is a duplicate negative subset, not an alternate ordering or harmless rendering difference.

**Proposed causal test (not performed):** Restore the full three-subset sentence and positive-sign positions at fixed capacity, with matched negative-sign and random-position controls; compare generation at the final subset sign.

**Provenance:** input-map SHA-256 `e944f35889f9bc51293b163d1390cfa8af6b11c30bd9cd6efd5e360e6bf3769f`; SnapKV trace SHA-256 `200f8db787333a4e4fd09bc14192ca53c5f17f8970d4944d0ffc290dab047dbd`. Per-token counts, all per-layer/head capacities, all occurrences, and allocation records are in `case_metrics.json` under `snapkv-056`.

## #78 — Dataset names are extrapolated to unsupported later years

**Candidate:** Likely unsupported names and missing dataset variants; human verification pending

**Question:** What are the datasets used in this community for research?

ID: `b321c147c0e0a8a35ee8738ad89326ecad1509bf591b4233` · [complete supplied context](contexts/question_078.txt)

**Reference answer(s), not an infallible gold judgment:**

```text
URPC2017, URPC2018, URPC2019, URPC2020_ZJ and URPC2020_DL.
```

**FullKV assessment:** FullKV names the five URPC entries and UDD. UDD is present in both the table and source prose, even though the reference answer omits it.

**Observed answer difference:** SnapKV collapses the two 2020 variants and invents URPC2021 through URPC2025, which do not occur in the supplied context. It also omits UDD; judge its required inclusion from the question scope rather than the reference alone.

| Method | Official F1 (0–1) | Tokens | Stop |
|---|---:|---:|---|
| FullKV | 0.9231 | 39 | eos |
| SnapKV | 0.4000 | 45 | eos |
| PyramidKV | 0.3333 | 60 | eos |
| AdaKV (Factory Ada-SnapKV) | 0.5000 | 30 | eos |
| HeadKV (Factory HeadKV-R2) | 0.3158 | 64 | length_limit |

**FullKV exact output:**

```text
URPC2017, URPC2018, URPC2019, URPC2020$_{ZJ}$, URPC2020$_{DL}$, and UDD.
```

**SnapKV exact output:**

```text
URPC2017, URPC2018, URPC2019, URPC2020, URPC2021, URPC2022, URPC2023, URPC2024, URPC2025
```

**PyramidKV exact output:**

```text
URPC2017, URPC2018, URPC2019, URPC2020, URPC2017, URPC2018, URPC2019, URPC2020, URPC2017, URPC2018, URPC2019, URPC2020
```

**AdaKV (Factory Ada-SnapKV) exact output:**

```text
URPC2017, URPC2018, URPC2019, URPC2020, URPC2021, URPC2022
```

**HeadKV (Factory HeadKV-R2) exact output:**

```text
URPC2017, URPC2018, URPC2019, URPC2020, URPC2020, URPC2020, URPC2020, URPC2020, URPC2020, URPC2020, URPC2020, URPC2020, URPC2020
```

### Source evidence and actual retention

Retention is the fraction of mapped evidence tokens retained across 32 layers × 8 KV heads. “All tokens” counts pairs retaining the entire quoted span (or all literal occurrences combined); it is not a requirement for understanding. “Union” asks whether each token remains anywhere.

| Evidence | Occurrences | Tokens | Retention | All tokens / 256 pairs | Union | L0–7 / L8–15 / L16–23 / L24–31 |
|---|---:|---:|---:|---:|---:|---|
| E1: Zhanjiang variant occurrences | 5 | 46 | 0.4% | 0 | 47.8% | 0.3% / 0.2% / 0.8% / 0.4% |
| E2: Dalian variant occurrences | 4 | 32 | 0.3% | 0 | 31.2% | 0.0% / 0.6% / 0.7% / 0.0% |
| E3: UDD occurrences | 2 | 4 | 2.7% | 0 | 100.0% | 0.0% / 3.9% / 3.9% / 3.1% |
| E4: 2017 dataset occurrences | 6 | 24 | 6.3% | 0 | 83.3% | 0.1% / 1.7% / 13.7% / 9.6% |
| E5: Dalian suffix alone, all four occurrences | 4 | 4 | 0.0% | 0 | 0.0% | 0.0% / 0.0% / 0.0% / 0.0% |

**E1 — Zhanjiang variant occurrences** (target; context character spans [1830, 1845), [2796, 2811), [2891, 2906), [7016, 7031), [7167, 7182))

```text
URPC2020$_{ZJ}$
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [1830, 1845) | 500, 501, 502, 503, 504, 505, 506, 507, 508 | 1.0% | 0 | 88.9% |
| [2796, 2811) | 792, 793, 794, 795, 796, 797, 798, 799, 800 | 0.1% | 0 | 33.3% |
| [2891, 2906) | 826, 827, 828, 829, 830, 831, 832, 833, 834, 835 | 0.0% | 0 | 10.0% |
| [7016, 7031) | 1737, 1738, 1739, 1740, 1741, 1742, 1743, 1744, 1745 | 1.1% | 0 | 100.0% |
| [7167, 7182) | 1786, 1787, 1788, 1789, 1790, 1791, 1792, 1793, 1794 | 0.0% | 0 | 11.1% |

**E2 — Dalian variant occurrences** (target; context character spans [1881, 1896), [2837, 2852), [7236, 7251), [7505, 7520))

```text
URPC2020$_{DL}$
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [1881, 1896) | 531, 532, 533, 534, 535, 536, 537, 538 | 0.2% | 0 | 62.5% |
| [2837, 2852) | 808, 809, 810, 811, 812, 813, 814, 815 | 0.0% | 0 | 0.0% |
| [7236, 7251) | 1807, 1808, 1809, 1810, 1811, 1812, 1813, 1814 | 0.0% | 0 | 0.0% |
| [7505, 7520) | 1878, 1879, 1880, 1881, 1882, 1883, 1884, 1885 | 1.1% | 0 | 62.5% |

**E3 — UDD occurrences** (target; context character spans [1932, 1935), [7725, 7728))

```text
UDD
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [1932, 1935) | 561, 562 | 1.6% | 4 | 100.0% |
| [7725, 7728) | 1938, 1939 | 3.9% | 10 | 100.0% |

**E4 — 2017 dataset occurrences** (competing; context character spans [484, 492), [1701, 1709), [2442, 2450), [2563, 2571), [5466, 5474), [6069, 6077))

```text
URPC2017
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [484, 492) | 118, 119, 120, 121 | 12.2% | 24 | 100.0% |
| [1701, 1709) | 426, 427, 428, 429 | 13.2% | 33 | 100.0% |
| [2442, 2450) | 703, 704, 705, 706 | 1.5% | 1 | 100.0% |
| [2563, 2571) | 728, 729, 730, 731 | 0.0% | 0 | 0.0% |
| [5466, 5474) | 1386, 1387, 1388, 1389 | 1.2% | 3 | 100.0% |
| [6069, 6077) | 1505, 1506, 1507, 1508 | 9.7% | 19 | 100.0% |

**E5 — Dalian suffix alone, all four occurrences** (target; context character spans [1892, 1894), [2848, 2850), [7247, 7249), [7516, 7518))

```text
DL
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [1892, 1894) | 537 | 0.0% | 0 | 0.0% |
| [2848, 2850) | 814 | 0.0% | 0 | 0.0% |
| [7247, 7249) | 1813 | 0.0% | 0 | 0.0% |
| [7516, 7518) | 1884 | 0.0% | 0 | 0.0% |

**Whole-context absence check (case-insensitive literal search):** `URPC2021`: 0, `URPC2022`: 0, `URPC2023`: 0, `URPC2024`: 0, `URPC2025`: 0. This does not search external documents.

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 0.4% | 0.3% | 0.8% | 2.2% |
| E2 | 100.0% | 0.3% | 0.2% | 0.8% | 2.4% |
| E3 | 100.0% | 2.7% | 1.8% | 3.9% | 8.6% |
| E4 | 100.0% | 6.3% | 4.9% | 8.2% | 11.8% |
| E5 | 100.0% | 0.0% | 0.0% | 0.0% | 0.3% |

**Actual capacity:** 128–128 retained input tokens per layer/head, including the 8-token recent window; 32,768 head-token slots in total. Allocation mode: `uniform`.

**Selection-score check:** Counts below/equal/above the lowest selected historical score, compared separately within each head. Equal scores include ties and cannot predict selection by themselves; these scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 11712 | 19 | 45 | 11776 |
| E2 | 8159 | 8 | 25 | 8192 |
| E3 | 992 | 6 | 26 | 1024 |
| E4 | 5746 | 19 | 379 | 6144 |
| E5 | 1024 | 0 | 0 | 1024 |

**Cause hypothesis, not a finding:** The 2020_ZJ and 2020_DL label spans have only 0.4% and 0.3% mean retention across all literal occurrences, compared with 6.3% for URPC2017. This supports testing loss of fine dataset-name distinctions versus preservation of the yearly-list pattern. It does not prove why the model extrapolated new years, and this answer stops at EOS rather than the 64-token cap.

**Other explanations to retain:**

- Autoregressive year-list continuation can generate unsupported names despite retained evidence.
- The reference omits source-supported UDD, so lexical scoring partially reflects annotation scope rather than factual correctness.

### Teammate checks

1. Read the source table and the dataset descriptions, separating 2020_ZJ and 2020_DL.
2. Verify that 2021-2025 names are unsupported by this supplied context; do not use present-day dataset availability to grade this source-grounded task.
3. Treat UDD as source-supported; separate invented years, omitted variants, duplication, and token-cap effects.

**Proposed causal test (not performed):** Restore all 2020 variant and table-list positions with fixed-capacity swaps; compare year-only and random controls, and measure whether unsupported continuation changes under a shared prefix.

**Provenance:** input-map SHA-256 `8b68089c7831aca42118a62d6fdeb42a5f99f7bd6358e686a6807e827d66e048`; SnapKV trace SHA-256 `6c7977871a09e1b28f9c0d268531aa1f3070e8f36880efe9ac6fe3a874da06dc`. Per-token counts, all per-layer/head capacities, all occurrences, and allocation records are in `case_metrics.json` under `snapkv-078`.
