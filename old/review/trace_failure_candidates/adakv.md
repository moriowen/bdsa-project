# AdaKV (Factory Ada-SnapKV): five failure candidates

Experiment `main_16mib_trace_20261103`. **AI-selected candidates; human labels and causal explanations remain unverified.**

[Index and measurement definitions](README.md) · [Alignment correction](ALIGNMENT_CORRECTION.md) · [Machine-readable measurements](case_metrics.json)

Each # is the new run’s `evaluation_order`, not a dataset row or an old pilot number. FullKV is assessed separately. All measurements below use the derived, byte-verified source mapping.

## #1 — Anisotropic scaling exponents are replaced by a different formula

**Candidate:** Likely semantic formula error; human verification pending.

**Question:** What is the scaling form for the alternative order parameter O?

ID: `22034e095a602824678c4028e6f605919ce520270dc06089` · [complete supplied context](contexts/question_001.txt)

**Reference answer(s), not an infallible gold judgment:**

```text
O(t, L_{\parallel}; S_\Delta) = L_{\parallel}^{-\beta/[\nu(1+\Delta)]} \tilde f_O(t/L_{\parallel}^{z/(1+\Delta)}; S_\Delta).
```

**FullKV assessment:** FullKV reproduces the displayed scaling law, including the (1+Delta) factors in both powers and the S_Delta argument. Its spacing differences are not mathematical differences; a reviewer should confirm equivalence of the rendered formula.

**Observed answer difference:** AdaKV writes O(t,L_parallel)=L_parallel^(-beta/nu) f(t/L_parallel^(z nu)). The source has -beta/[nu(1+Delta)] and z/(1+Delta). This changes the powers rather than only the notation. The S_Delta dependence is also omitted. Both answers ended with EOS, so output truncation does not explain the difference.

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
| E1: Complete displayed scaling law | 1 | 56 | 13.9% | 0 | 100.0% | 0.8% / 9.4% / 29.6% / 15.8% |
| E2: Amplitude exponent with anisotropy correction | 1 | 11 | 10.0% | 2 | 100.0% | 0.0% / 4.8% / 27.8% / 7.5% |
| E3: Time-rescaling exponent | 1 | 6 | 0.9% | 1 | 100.0% | 0.0% / 1.0% / 1.6% / 1.0% |
| E4: Different short-time approximation discussed nearby | 1 | 16 | 7.9% | 0 | 100.0% | 1.2% / 3.8% / 18.0% / 8.7% |

**E1 — Complete displayed scaling law** (target; context character spans [905, 1033))

```text
O (t, L_{\parallel} ; S_\Delta) = L_{\parallel}^{-\beta/[\nu(1+\Delta)]} \tilde f_O (t/L_{\parallel}^{z/(1+\Delta)} ; S_\Delta).
```

Original input token positions: 261–316 (56 tokens).

**E2 — Amplitude exponent with anisotropy correction** (target; context character spans [954, 976))

```text
-\beta/[\nu(1+\Delta)]
```

Original input token positions: 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291.

**E3 — Time-rescaling exponent** (target; context character spans [1007, 1019))

```text
z/(1+\Delta)
```

Original input token positions: 306, 307, 308, 309, 310, 311.

**E4 — Different short-time approximation discussed nearby** (competing; context character spans [1553, 1589))

```text
O \sim t^{\alpha} L_\parallel^{-1/2}
```

Original input token positions: 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477, 478, 479, 480, 481, 482.

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 11.9% | 9.4% | 13.9% | 18.9% |
| E2 | 100.0% | 7.7% | 6.2% | 10.0% | 16.4% |
| E3 | 100.0% | 0.4% | 0.3% | 0.9% | 6.1% |
| E4 | 100.0% | 4.8% | 3.4% | 7.9% | 13.9% |

**Actual capacity:** 44–332 retained input tokens per layer/head, including the 8-token recent window; 32,761 head-token slots in total. Allocation mode: `input_adaptive_within_layer`.

**Selection-score check:** Counts below/equal/above the lowest selected historical score, compared separately within each head. Equal scores include ties and cannot predict selection by themselves; these scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 12294 | 93 | 1949 | 14336 |
| E2 | 2528 | 9 | 279 | 2816 |
| E3 | 1522 | 0 | 14 | 1536 |
| E4 | 3765 | 23 | 308 | 4096 |

**Cause hypothesis, not a finding:** The six-token time exponent z/(1+Delta) has only 0.91% retention over token-by-layer/head pairs, and only one of the 256 pairs retains the entire exponent. The amplitude exponent has 10.05% retention and two complete pairs. Every exponent token survives somewhere, so this is sparse direct availability rather than total deletion. AdaKV's unequal per-head allocation is observable, but the trace does not show that its allocation, rather than its scoring or subsequent model behavior, caused substitution with a familiar formula.

**Other explanations to retain:**

- The model may reconstruct a familiar formula incorrectly even when the exact expression is retained in some heads.
- Token-level F1 underestimates FullKV because mathematical punctuation and whitespace are not handled as algebraic equivalence.
- A reader may simplify some symbols when parameters are held fixed, but that does not automatically justify either changed exponent here.
- The nearby short-time approximation concerns a different form and does not by itself license AdaKV's expression.

### Teammate checks

1. Render the source, FullKV, and AdaKV formulas and compare the sign, numerator, denominator, and time exponent symbol by symbol.
2. Decide whether omitting S_Delta alone would be acceptable, separately from the changed exponents.
3. Inspect every literal occurrence of the two exponent strings in the source-to-token map, and compare retention across all layers and native KV heads rather than treating one retained head as universal access.
4. Mark FullKV correctness and AdaKV correctness independently; keep the causal label unproven.

**Proposed causal test (not performed):** After identifying the exponent-token spans, use a paired diagnostic run that restores their K/V positions in specified layer/head caches while replacing the same number of non-target positions and preserving each head's budget. Include a matched random-position replacement control and compare generated tokens. This intervention has not been run.

**Provenance:** input-map SHA-256 `a789b45cd0f70dd3660d326bb7090765977232baf815c54759f3e9db6fada06b`; AdaKV (Factory Ada-SnapKV) trace SHA-256 `d8b3515bd83ea63a6d6f7b0d385cf759c0103c274531350cceb67272ce698234`. Per-token counts, all per-layer/head capacities, all occurrences, and allocation records are in `case_metrics.json` under `adakv-001`.

## #30 — GPT-2 is replaced by unsupported GPT-3, GPT-4, and GPT-5

**Candidate:** Likely unsupported model-name additions and omission of a tested model; human verification pending.

**Question:** What models were used for dialect identification?

ID: `635ad5e3696e0d297f3ea8909d42975a5c1eb49a7f4a8466` · [complete supplied context](contexts/question_030.txt)

**Reference answer(s), not an infallible gold judgment:**

```text
BERT, RoBERTa, ELECTRA, GPT-2, and XLM-RoBERTa.
```

**FullKV assessment:** FullKV lists the five explicitly tested model families from the methods paragraph: XLM-RoBERTa, BERT, ELECTRA, GPT-2, and RoBERTa. The order differs but the set matches the source.

**Observed answer difference:** AdaKV retains four named families but omits GPT-2 and adds GPT-3, GPT-4, and GPT-5. None of these three added model names occurs in the supplied context. GPT-2 appears five times as that exact string and once as GPT- 2. Both outputs ended with EOS.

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
| E1: Explicit list of models used for dialect identification | 1 | 35 | 12.6% | 0 | 97.1% | 0.6% / 9.9% / 20.8% / 19.2% |
| E2: Independent experimental list with a spaced GPT-2 spelling | 1 | 38 | 12.8% | 0 | 100.0% | 0.5% / 5.8% / 25.0% / 19.8% |
| E3: GPT-2 mentions throughout the source | 5 | 20 | 5.6% | 0 | 80.0% | 0.3% / 2.9% / 6.7% / 12.3% |
| E4: General GPT-family background, not a license for later version numbers | 1 | 20 | 0.4% | 0 | 45.0% | 0.4% / 0.0% / 0.0% / 1.4% |

**E1 — Explicit list of models used for dialect identification** (target; context character spans [7290, 7427))

```text
For the task of dialect identification we experimented with several pretrained models like XLM-RoBERTa, BERT, ELECTRA, GPT-2 and RoBERTa.
```

Original input token positions: 1465–1499 (35 tokens).

**E2 — Independent experimental list with a spaced GPT-2 spelling** (target; context character spans [7715, 7853))

```text
For the task of Dialect Identification we have tried various language specific models like XLM-RoBERTa, BERT, ELECTRA, RoBERTa and GPT- 2.
```

Original input token positions: 1568–1605 (38 tokens).

**E3 — GPT-2 mentions throughout the source** (target; context character spans [3946, 3951), [7409, 7414), [8369, 8374), [8561, 8566), [12545, 12550))

```text
GPT-2
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [3946, 3951) | 797, 798, 799, 800 | 0.0% | 0 | 0.0% |
| [7409, 7414) | 1491, 1492, 1493, 1494 | 17.3% | 34 | 100.0% |
| [8369, 8374) | 1728, 1729, 1730, 1731 | 2.5% | 2 | 100.0% |
| [8561, 8566) | 1764, 1765, 1766, 1767 | 1.4% | 2 | 100.0% |
| [12545, 12550) | 2608, 2609, 2610, 2611 | 6.6% | 16 | 100.0% |

**E4 — General GPT-family background, not a license for later version numbers** (competing; context character spans [3901, 3982))

```text
Moreover, autoregressive models like GPT and GPT-2 have also shown their prowess.
```

Original input token positions: 787–806 (20 tokens).

**Whole-context absence check (case-insensitive literal search):** `GPT-3`: 0, `GPT-4`: 0, `GPT-5`: 0. This does not search external documents.

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 10.7% | 8.3% | 12.6% | 17.9% |
| E2 | 100.0% | 10.6% | 8.1% | 12.8% | 17.7% |
| E3 | 100.0% | 4.8% | 3.0% | 5.6% | 9.7% |
| E4 | 100.0% | 0.2% | 0.1% | 0.4% | 1.3% |

**Actual capacity:** 46–348 retained input tokens per layer/head, including the 8-token recent window; 32,776 head-token slots in total. Allocation mode: `input_adaptive_within_layer`.

**Selection-score check:** Counts below/equal/above the lowest selected historical score, compared separately within each head. Equal scores include ties and cannot predict selection by themselves; these scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 7805 | 51 | 1104 | 8960 |
| E2 | 8456 | 60 | 1212 | 9728 |
| E3 | 4821 | 29 | 270 | 5120 |
| E4 | 5097 | 0 | 23 | 5120 |

**Cause hypothesis, not a finding:** One of the five literal GPT-2 occurrences has all four overlapping input tokens absent from every pair, but the other four remain at least partly available and are each complete in some pairs. Across the five occurrences, retention is 5.57%; the two explicit model lists have about 12.6–12.8% retention. Thus the answer's invented GPT-3/4/5 sequence is consistent with unreliable extraction of a specific version, but a claim that AdaKV erased every GPT-2 mention is contradicted by the trace. Allocation and causal influence still require an intervention.

**Other explanations to retain:**

- Prior knowledge or list-completion behavior could produce newer GPT version numbers even if GPT-2 survives in the cache.
- The question could refer to all tested models or only the final winning combination; neither reading supports GPT-3/4/5 in this source.
- Repeated GPT-2 mentions and the GPT- 2 spelling mean that checking only one occurrence can falsely suggest the evidence was entirely dropped.

### Teammate checks

1. Verify the intended scope: tested model families versus the final selected pipeline, and apply the same criterion to FullKV and AdaKV.
2. Search the entire context for GPT-2, GPT- 2, and the added versions, including punctuation variants; confirm that the additions lack source support.
3. Inspect retention of all repeated GPT-2 mentions and both complete lists before stating that the version information is missing.
4. Separate the omitted GPT-2 item from the three unsupported additions in the correctness label.

**Proposed causal test (not performed):** Use the complete tested-model lists and all GPT-2 occurrences as alternative evidence spans. In paired runs, restore selected missing version/list positions at a fixed per-head budget and compare against equally sized random restorations. Test whether GPT-2 returns and GPT-3/4/5 disappear, while preserving the original prompt and generation settings. Not yet performed.

**Provenance:** input-map SHA-256 `4d19c42f3ae9e0d1f622199f4377e8db16a2de54e67f36cd0b516f27e8b8d17d`; AdaKV (Factory Ada-SnapKV) trace SHA-256 `c169eaaeda765b739fd3ddaa42f7ca8e864c86f12ecae3093d798e40b8cfd98d`. Per-token counts, all per-layer/head capacities, all occurrences, and allocation records are in `case_metrics.json` under `adakv-030`.

## #50 — A generic gene-therapy phrase replaces a publication in the requested journal

**Candidate:** Likely unsupported publication title and failure of the journal constraint; human verification pending.

**Question:** What are the titles of one of Kam W. Leong's publications in Journal of Controlled Release?

ID: `edbbdb9727c3a51310d24895d08c5a90673cb9d514770878` · [complete supplied context](contexts/question_050.txt)

**Reference answer(s), not an infallible gold judgment:**

```text
Sustained viral gene delivery through core-shell fibers and Gene transfer to hemophilia A mice via oral delivery of FVIII-chitosan nanoparticles.
```

**FullKV assessment:** FullKV supplies one explicitly listed Journal of Controlled Release article, with its correct journal and bibliographic details. The question asks for one publication, so the reviewer should not require both titles simply because the reference lists two.

**Observed answer difference:** AdaKV answers 'Gene Therapy and Gene Regulation'. That exact title is absent, and 'Gene Regulation' does not occur anywhere in the context. The source has two explicit Journal of Controlled Release entries. Several other entries mention gene therapy, but those are different titles or journals. Both outputs ended with EOS.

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
| E1: Journal-qualified title used by FullKV | 1 | 42 | 10.7% | 0 | 100.0% | 0.3% / 9.2% / 21.7% / 11.8% |
| E2: Second acceptable title in the requested journal | 1 | 34 | 7.4% | 0 | 100.0% | 0.5% / 7.3% / 16.1% / 5.7% |
| E3: Gene-therapy title in a different journal | 1 | 45 | 0.1% | 0 | 8.9% | 0.0% / 0.0% / 0.0% / 0.3% |
| E4: Controlled release occurs in an unrelated title, not the requested journal | 1 | 44 | 1.7% | 0 | 65.9% | 4.2% / 0.0% / 0.7% / 1.8% |

**E1 — Journal-qualified title used by FullKV** (target; context character spans [6021, 6172))

```text
Gene transfer to hemophilia A mice via oral delivery of FVIII-chitosan nanoparticles, Journal of Controlled Release, vol. 132 no. 3 (2008), pp. 252-259
```

Original input token positions: 2032–2073 (42 tokens).

**E2 — Second acceptable title in the requested journal** (target; context character spans [4693, 4813))

```text
Sustained viral gene delivery through core-shell fibers, Journal of Controlled Release, vol. 139 no. 1 (2009), pp. 48-55
```

Original input token positions: 1594–1627 (34 tokens).

**E3 — Gene-therapy title in a different journal** (competing; context character spans [8768, 8942))

```text
Radioresponsive tumor necrosis factor-related apoptosisinducing ligand (TRAIL) gene therapy for malignant brain tumors, Cancer Gene Therapy, vol. 14 no. 8 (2007), pp. 706-716
```

Original input token positions: 2975–3019 (45 tokens).

**E4 — Controlled release occurs in an unrelated title, not the requested journal** (competing; context character spans [12906, 13037))

```text
Controlled release of heparin from poly(epsilon-caprolactone) electrospun fibers, Biomaterials, vol. 27 no. 9 (2006), pp. 2042-2050
```

Original input token positions: 4350–4393 (44 tokens).

**Whole-context absence check (case-insensitive literal search):** `Gene transfer to hemophilia B mice using a self-inactivating retroviral vector`: 0, `Gene Therapy and Gene Regulation`: 0. This does not search external documents.

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 9.9% | 7.9% | 10.7% | 14.3% |
| E2 | 100.0% | 5.8% | 5.2% | 7.4% | 11.6% |
| E3 | 100.0% | 0.1% | 0.0% | 0.1% | 0.3% |
| E4 | 100.0% | 1.9% | 2.8% | 1.7% | 1.5% |

**Actual capacity:** 39–354 retained input tokens per layer/head, including the 8-token recent window; 32,771 head-token slots in total. Allocation mode: `input_adaptive_within_layer`.

**Selection-score check:** Counts below/equal/above the lowest selected historical score, compared separately within each head. Equal scores include ties and cannot predict selection by themselves; these scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 9589 | 17 | 1146 | 10752 |
| E2 | 8052 | 17 | 635 | 8704 |
| E3 | 11510 | 2 | 8 | 11520 |
| E4 | 11064 | 44 | 156 | 11264 |

**Cause hypothesis, not a finding:** Both acceptable title-plus-journal spans have 100% token union coverage across layer/head pairs, with 10.74% and 7.39% retention respectively; no single pair retains either entire long span. The two chosen competing entries have lower retention (0.08% and 1.68%). These observations do not support a simple account in which unrelated entries displaced all correct evidence. Fragmented title-journal availability or a failure to use retained evidence remain possible explanations for the fabricated title, without demonstrating an AdaKV-specific allocation cause.

**Other explanations to retain:**

- The model may generate a plausible scholarly title from prior knowledge instead of copying a retained title.
- The phrase 'Controlled release' also appears in a Biomaterials article title, so simple keyword matching can confuse title text with journal identity.
- The reference contains two titles while the question asks for one, making raw F1 an unsuitable complete correctness test.
- Related gene-therapy passages may be distractors, but the fabricated phrase is not a literal copy of those passages.

### Teammate checks

1. Check that the proposed answer is an actual title and that its bibliographic row names Journal of Controlled Release.
2. Accept either source-supported Journal of Controlled Release title when judging the 'one publication' request.
3. Verify absence of the exact AdaKV title and of 'Gene Regulation' across the full bibliography.
4. Inspect title and journal tokens together for both valid entries; do not count survival of the generic word 'gene' as survival of the required bibliographic relation.

**Proposed causal test (not performed):** Restore the title-and-journal positions for one valid entry in paired fixed-budget layer/head interventions, with a control restoring a similarly sized unrelated bibliography entry. Compare whether the answer becomes that exact title in the requested journal. This is a proposed intervention, not a causal finding.

**Provenance:** input-map SHA-256 `fa6e14b96dcb9d88280ae8b3e27fae6a61d38ed1d291ce72b34a94d7922d5975`; AdaKV (Factory Ada-SnapKV) trace SHA-256 `0103d88cb63f4d97c50303e132c6cc85d7197b45ff858eb699ba5ef059f7eaa8`. Per-token counts, all per-layer/head capacities, all occurrences, and allocation records are in `case_metrics.json` under `adakv-050`.

## #65 — A rise-then-fall relationship is reduced to a monotonic increase

**Candidate:** Likely materially incomplete relationship; human verification pending despite AdaKV's higher lexical F1.

**Question:** How does the transition probability of the environment affect the learning rate in the static agent?

ID: `7ae0ad8d4ded2dee79251ff4f951ecfcabad31d8b4f896ae` · [complete supplied context](contexts/question_065.txt)

**Reference answer(s), not an infallible gold judgment:**

```text
As the transition probability increases, the learning rate initially rises and then declines.
```

**FullKV assessment:** FullKV states that the learning rate increases only up to a point and then declines, which matches the explicit static-agent description. It does not mention the eventual approach to zero, but captures the nonmonotonic relationship asked about.

**Observed answer difference:** AdaKV says only that the learning rate increases as transition probability increases. It omits the peak and subsequent decline, turning the source's conditional trend into an apparently monotonic one. AdaKV's F1 is higher than FullKV's on this item, so selecting failures only by an F1 drop would miss it. Both outputs ended with EOS.

| Method | Official F1 (0–1) | Tokens | Stop |
|---|---:|---:|---|
| FullKV | 0.3448 | 25 | eos |
| SnapKV | 0.6667 | 11 | eos |
| PyramidKV | 0.6667 | 11 | eos |
| AdaKV (Factory Ada-SnapKV) | 0.6667 | 11 | eos |
| HeadKV (Factory HeadKV-R2) | 0.5882 | 10 | eos |

**FullKV exact output:**

```text
The learning rate increases with the transition probability, but only up to a certain point, after which it begins to decline.
```

**SnapKV exact output:**

```text
The learning rate increases as the transition probability increases.
```

**PyramidKV exact output:**

```text
The learning rate increases as the transition probability increases.
```

**AdaKV (Factory Ada-SnapKV) exact output:**

```text
The learning rate increases as the transition probability increases.
```

**HeadKV (Factory HeadKV-R2) exact output:**

```text
The learning rate increases with the transition probability.
```

### Source evidence and actual retention

Retention is the fraction of mapped evidence tokens retained across 32 layers × 8 KV heads. “All tokens” counts pairs retaining the entire quoted span (or all literal occurrences combined); it is not a requirement for understanding. “Union” asks whether each token remains anywhere.

| Evidence | Occurrences | Tokens | Retention | All tokens / 256 pairs | Union | L0–7 / L8–15 / L16–23 / L24–31 |
|---|---:|---:|---:|---:|---:|---|
| E1: Complete nonmonotonic static-agent relationship | 1 | 41 | 10.4% | 0 | 100.0% | 0.3% / 6.8% / 23.8% / 10.6% |
| E2: Critical downturn clause | 1 | 14 | 9.7% | 9 | 100.0% | 0.0% / 6.2% / 24.8% / 7.8% |
| E3: Explanation of the rising part only | 1 | 32 | 0.5% | 0 | 43.8% | 0.1% / 0.6% / 0.5% / 0.7% |
| E4: Related moving-agent result with a different low-transition regime | 1 | 21 | 20.3% | 17 | 100.0% | 0.7% / 16.4% / 41.0% / 23.1% |

**E1 — Complete nonmonotonic static-agent relationship** (target; context character spans [16400, 16610))

```text
When keeping everything else the same, the learning rate rapidly rises as we increase the transition probability from 0, and after reaching a peak, it begins to decline slowly, eventually reaching zero (Fig. ).
```

Original input token positions: 3293–3333 (41 tokens).

**E2 — Critical downturn clause** (target; context character spans [16525, 16601))

```text
after reaching a peak, it begins to decline slowly, eventually reaching zero
```

Original input token positions: 3316, 3317, 3318, 3319, 3320, 3321, 3322, 3323, 3324, 3325, 3326, 3327, 3328, 3329.

**E3 — Explanation of the rising part only** (competing; context character spans [16870, 17047))

```text
As the rate of environmental transition increases, faster learning is required to speed up convergence in order to exploit the (comparatively shorter) stays in each environment.
```

Original input token positions: 3380–3411 (32 tokens).

**E4 — Related moving-agent result with a different low-transition regime** (competing; context character spans [22289, 22394))

```text
We find that as the probability of transition increases, the evolved learning rate η p decreases (Fig. ).
```

Original input token positions: 4551–4571 (21 tokens).

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 8.1% | 6.3% | 10.4% | 15.2% |
| E2 | 100.0% | 7.3% | 5.1% | 9.7% | 15.5% |
| E3 | 100.0% | 0.3% | 0.2% | 0.5% | 3.0% |
| E4 | 100.0% | 17.9% | 14.7% | 20.3% | 23.8% |

**Actual capacity:** 35–341 retained input tokens per layer/head, including the 8-token recent window; 32,769 head-token slots in total. Allocation mode: `input_adaptive_within_layer`.

**Selection-score check:** Counts below/equal/above the lowest selected historical score, compared separately within each head. Equal scores include ties and cannot predict selection by themselves; these scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 9384 | 41 | 1071 | 10496 |
| E2 | 3228 | 13 | 343 | 3584 |
| E3 | 8148 | 5 | 39 | 8192 |
| E4 | 4274 | 25 | 1077 | 5376 |

**Cause hypothesis, not a finding:** The decisive downturn clause has 9.71% retention, 100% token union coverage, and all 14 tokens retained together in nine layer/head pairs. The rising-only explanatory passage has just 0.49% retention and 43.75% union coverage. Consequently, the observed omission cannot be explained by complete deletion of the downturn or by a measured preference for this selected rising-only passage. The model may fail to use retained qualifying evidence or compress the answer to one phase; an intervention is needed to distinguish these possibilities from an allocation effect.

**Other explanations to retain:**

- The answer may be an over-short summary of a retained passage rather than a failure to retain that passage.
- Static and moving agents are discussed nearby; confusing their regimes is possible, though AdaKV's increase-only answer does not match the quoted moving-agent decrease either.
- The passage discusses other variables, such as environmental distance and noise, whose effects must not be substituted for transition probability.
- Lexical F1 rewards overlapping terms without establishing whether the condition or reversal was preserved.

### Teammate checks

1. Confirm that the question concerns the static agent and transition probability, rather than the moving agent, environmental distance, or noise.
2. Decide whether omission of the downturn changes the answer's meaning enough to label it incorrect or materially incomplete.
3. Compare the retained positions for the full relationship, the downturn clause, and the rising-only explanation, including possible repeated statements elsewhere.
4. Record that both answers terminated normally and that higher AdaKV F1 does not settle semantic correctness.

**Proposed causal test (not performed):** At equal per-head capacity, restore missing positions from the downturn clause while using the rising-clause and random-position restorations as controls. Test whether the answer adds the peak/decline under the unchanged question. A follow-up prompt that explicitly asks for both regimes may diagnose instruction sensitivity, but is a separate condition and not a substitute for the fixed-prompt intervention. Neither test has been run.

**Provenance:** input-map SHA-256 `63d745feccd458bb99c267b228b1b90661c0995c7201398654c4de0a8eae5d30`; AdaKV (Factory Ada-SnapKV) trace SHA-256 `0f4488c183a2c6fb214a0151313781c45b6a07bcb21adbc1026a36c918883559`. Per-token counts, all per-layer/head capacities, all occurrences, and allocation records are in `case_metrics.json` under `adakv-065`.

## #78 — The dataset list is extended with unsupported years

**Candidate:** Likely unsupported dataset additions plus loss of the two 2020 variants; human verification pending.

**Question:** What are the datasets used in this community for research?

ID: `b321c147c0e0a8a35ee8738ad89326ecad1509bf591b4233` · [complete supplied context](contexts/question_078.txt)

**Reference answer(s), not an infallible gold judgment:**

```text
URPC2017, URPC2018, URPC2019, URPC2020_ZJ and URPC2020_DL.
```

**FullKV assessment:** FullKV gives the five URPC entries plus UDD. UDD is explicitly present in both the collected-dataset table and the background list, so its addition is source-supported even though it is absent from the short reference. A reviewer should resolve the question's intended scope before judging that addition.

**Observed answer difference:** AdaKV lists URPC2017, URPC2018, URPC2019, URPC2020, URPC2021, and URPC2022. The source distinguishes URPC2020_ZJ from URPC2020_DL and contains no URPC2021 or URPC2022. AdaKV stopped with EOS rather than hitting the output limit; unsupported years should therefore be assessed separately from truncation or repetition seen in other methods.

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
| E1: The two distinct 2020 dataset names | 1 | 41 | 0.2% | 0 | 46.3% | 0.0% / 0.3% / 0.5% / 0.0% |
| E2: First 2020 variant in the source table and prose | 5 | 46 | 0.8% | 0 | 52.2% | 0.1% / 0.3% / 1.6% / 1.4% |
| E3: Second 2020 variant in the source table and prose | 4 | 32 | 0.8% | 0 | 31.2% | 0.0% / 1.3% / 1.4% / 0.5% |
| E4: UDD is a real listed dataset, not a FullKV hallucination | 1 | 34 | 1.2% | 0 | 52.9% | 0.0% / 2.5% / 2.1% / 0.2% |
| E5: Earlier prose emphasizes the familiar yearly series | 1 | 24 | 13.0% | 2 | 100.0% | 0.3% / 12.6% / 26.3% / 13.0% |
| E6: Dalian suffix alone, all four occurrences | 4 | 4 | 0.0% | 0 | 0.0% | 0.0% / 0.0% / 0.0% / 0.0% |

**E1 — The two distinct 2020 dataset names** (target; context character spans [7167, 7302))

```text
URPC2020$_{ZJ}$ means the dataset released in the first URPC2020 and URPC2020$_{DL}$ means the dataset released in the second URPC2020.
```

Original input token positions: 1786–1826 (41 tokens).

**E2 — First 2020 variant in the source table and prose** (target; context character spans [1830, 1845), [2796, 2811), [2891, 2906), [7016, 7031), [7167, 7182))

```text
URPC2020$_{ZJ}$
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [1830, 1845) | 500, 501, 502, 503, 504, 505, 506, 507, 508 | 3.0% | 0 | 100.0% |
| [2796, 2811) | 792, 793, 794, 795, 796, 797, 798, 799, 800 | 0.1% | 0 | 33.3% |
| [2891, 2906) | 826, 827, 828, 829, 830, 831, 832, 833, 834, 835 | 0.0% | 0 | 0.0% |
| [7016, 7031) | 1737, 1738, 1739, 1740, 1741, 1742, 1743, 1744, 1745 | 0.9% | 0 | 66.7% |
| [7167, 7182) | 1786, 1787, 1788, 1789, 1790, 1791, 1792, 1793, 1794 | 0.3% | 0 | 66.7% |

**E3 — Second 2020 variant in the source table and prose** (target; context character spans [1881, 1896), [2837, 2852), [7236, 7251), [7505, 7520))

```text
URPC2020$_{DL}$
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [1881, 1896) | 531, 532, 533, 534, 535, 536, 537, 538 | 1.2% | 0 | 62.5% |
| [2837, 2852) | 808, 809, 810, 811, 812, 813, 814, 815 | 0.0% | 0 | 0.0% |
| [7236, 7251) | 1807, 1808, 1809, 1810, 1811, 1812, 1813, 1814 | 0.0% | 0 | 0.0% |
| [7505, 7520) | 1878, 1879, 1880, 1881, 1882, 1883, 1884, 1885 | 2.0% | 0 | 62.5% |

**E4 — UDD is a real listed dataset, not a FullKV hallucination** (target; context character spans [7720, 7832))

```text
{\bf UDD \cite{2020arXiv200301446W}}: This dataset contains 1,827 images for training and 400 images for testing
```

Original input token positions: 1936–1969 (34 tokens).

**E5 — Earlier prose emphasizes the familiar yearly series** (competing; context character spans [454, 539))

```text
beginning from 2017, in which URPC2017 and URPC2018 are most often used for research.
```

Original input token positions: 110–133 (24 tokens).

**E6 — Dalian suffix alone, all four occurrences** (target; context character spans [1892, 1894), [2848, 2850), [7247, 7249), [7516, 7518))

```text
DL
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [1892, 1894) | 537 | 0.0% | 0 | 0.0% |
| [2848, 2850) | 814 | 0.0% | 0 | 0.0% |
| [7247, 7249) | 1813 | 0.0% | 0 | 0.0% |
| [7516, 7518) | 1884 | 0.0% | 0 | 0.0% |

**Whole-context absence check (case-insensitive literal search):** `URPC2021`: 0, `URPC2022`: 0. This does not search external documents.

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 0.2% | 0.2% | 0.2% | 1.0% |
| E2 | 100.0% | 0.4% | 0.3% | 0.8% | 2.2% |
| E3 | 100.0% | 0.3% | 0.2% | 0.8% | 2.4% |
| E4 | 100.0% | 1.0% | 0.9% | 1.2% | 4.1% |
| E5 | 100.0% | 9.9% | 8.5% | 13.0% | 18.3% |
| E6 | 100.0% | 0.0% | 0.0% | 0.0% | 0.3% |

**Actual capacity:** 41–313 retained input tokens per layer/head, including the 8-token recent window; 32,759 head-token slots in total. Allocation mode: `input_adaptive_within_layer`.

**Selection-score check:** Counts below/equal/above the lowest selected historical score, compared separately within each head. Equal scores include ties and cannot predict selection by themselves; these scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 10477 | 0 | 19 | 10496 |
| E2 | 11677 | 2 | 97 | 11776 |
| E3 | 8123 | 4 | 65 | 8192 |
| E4 | 8594 | 12 | 98 | 8704 |
| E5 | 5333 | 31 | 780 | 6144 |
| E6 | 1024 | 0 | 0 | 1024 |

**Cause hypothesis, not a finding:** The sentence distinguishing the two 2020 releases has only 0.18% retention and 46.34% token union coverage. All five ZJ-name occurrences together have 0.84% retention; all four DL-name occurrences have 0.79%, and none is retained whole in any pair. In contrast, the selected early-year-series passage has 13.02% retention and full union coverage. This supports a concrete hypothesis of sparse direct access to the distinguishing suffixes combined with continuation of the familiar year sequence. It does not prove that the lost positions caused the invented 2021/2022 datasets, or that unequal Ada head budgets caused those losses.

**Other explanations to retain:**

- The language model may extrapolate consecutive years from prior knowledge despite retaining the exact source list.
- The reference excludes UDD even though the supplied context includes it; this is a scope/annotation issue, not evidence of a FullKV error.
- Question scope could mean historical community datasets or the datasets collected to build DUO; the unsupported 2021/2022 additions remain unsupported under either source-based reading.
- Repeated table and prose mentions mean that dropping one occurrence does not establish complete loss of a dataset name.

### Teammate checks

1. Normalize LaTeX subscripts only for readability and verify that URPC2020_ZJ and URPC2020_DL are distinct source entries.
2. Search the full context for URPC2021 and URPC2022 and confirm their absence; distinguish an invented label from a harmless formatting variation.
3. Treat UDD as source-supported and decide explicitly whether the question scope includes it; do not automatically mark it wrong because the reference omits it.
4. Inspect all occurrences of both 2020 suffixes, the table, and the explanatory sentence, recording retention across layer/head pairs and normal EOS termination.

**Proposed causal test (not performed):** Use fixed-budget paired interventions that restore missing ZJ/DL distinguishing positions and the two-variant explanation, with matched controls restoring early year labels or random positions. Check whether both 2020 variants return and unsupported 2021/2022 disappear. This has not been performed and must not be reported as an established cause.

**Provenance:** input-map SHA-256 `8b68089c7831aca42118a62d6fdeb42a5f99f7bd6358e686a6807e827d66e048`; AdaKV (Factory Ada-SnapKV) trace SHA-256 `a233bfeb473e03bb1c4b8f8e49d17c4946fa495fbaed5e987f1148aaf4d83f3f`. Per-token counts, all per-layer/head capacities, all occurrences, and allocation records are in `case_metrics.json` under `adakv-078`.
