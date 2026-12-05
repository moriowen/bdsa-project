# PyramidKV: five failure candidates

Experiment `main_16mib_trace_20261103`. **AI-selected candidates; human labels and causal explanations remain unverified.**

[Index and measurement definitions](README.md) · [Alignment correction](ALIGNMENT_CORRECTION.md) · [Machine-readable measurements](case_metrics.json)

Each # is the new run’s `evaluation_order`, not a dataset row or an old pilot number. FullKV is assessed separately. All measurements below use the derived, byte-verified source mapping.

## #1 — Anisotropy factors disappear from both exponents

**Candidate:** Likely substantive formula error, pending human review. The answer removes the (1+Delta) factors from the amplitude and time-scaling exponents, rather than merely changing LaTeX notation.

**Question:** What is the scaling form for the alternative order parameter O?

ID: `22034e095a602824678c4028e6f605919ce520270dc06089` · [complete supplied context](contexts/question_001.txt)

**Reference answer(s), not an infallible gold judgment:**

```text
O(t, L_{\parallel}; S_\Delta) = L_{\parallel}^{-\beta/[\nu(1+\Delta)]} \tilde f_O(t/L_{\parallel}^{z/(1+\Delta)}; S_\Delta).
```

**FullKV assessment:** FullKV reproduces the displayed scaling equation, including both anisotropy factors and the shape parameter S_Delta. Its F1 is below one because lexical scoring does not establish mathematical equivalence.

**Observed answer difference:** FullKV has -beta/[nu(1+Delta)] and z/(1+Delta); PyramidKV gives -beta/nu and z and omits S_Delta. Renaming the scaling function alone would not establish an error, but dropping the exponent factors changes the stated general scaling law.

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
| E1: Complete requested scaling equation | 1 | 56 | 9.4% | 0 | 96.4% | 1.1% / 10.3% / 20.6% / 5.5% |
| E2: Critical amplitude-exponent denominator | 1 | 7 | 4.9% | 1 | 100.0% | 0.0% / 7.1% / 12.1% / 0.2% |
| E3: Critical time-scaling exponent | 1 | 6 | 0.3% | 0 | 66.7% | 0.0% / 1.3% / 0.0% / 0.0% |
| E4: Nearby generic short-time power-law expression | 1 | 16 | 3.4% | 0 | 100.0% | 1.0% / 3.0% / 8.4% / 1.2% |

**E1 — Complete requested scaling equation** (target; context character spans [905, 1033))

```text
O (t, L_{\parallel} ; S_\Delta) = L_{\parallel}^{-\beta/[\nu(1+\Delta)]} \tilde f_O (t/L_{\parallel}^{z/(1+\Delta)} ; S_\Delta).
```

Original input token positions: 261–316 (56 tokens).

**E2 — Critical amplitude-exponent denominator** (target; context character spans [961, 976))

```text
[\nu(1+\Delta)]
```

Original input token positions: 285, 286, 287, 288, 289, 290, 291.

**E3 — Critical time-scaling exponent** (target; context character spans [1007, 1019))

```text
z/(1+\Delta)
```

Original input token positions: 306, 307, 308, 309, 310, 311.

**E4 — Nearby generic short-time power-law expression** (competing; context character spans [1553, 1589))

```text
O \sim t^{\alpha} L_\parallel^{-1/2}
```

Original input token positions: 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477, 478, 479, 480, 481, 482.

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 11.9% | 9.4% | 13.9% | 18.9% |
| E2 | 100.0% | 5.6% | 4.9% | 7.5% | 15.0% |
| E3 | 100.0% | 0.4% | 0.3% | 0.9% | 6.1% |
| E4 | 100.0% | 4.8% | 3.4% | 7.9% | 13.9% |

**Actual capacity:** 35–221 retained input tokens per layer/head, including the 8-token recent window; 32,768 head-token slots in total. Allocation mode: `layer_schedule`.

**Selection-score check:** Counts below/equal/above the lowest selected historical score, compared separately within each head. Equal scores include ties and cannot predict selection by themselves; these scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 12928 | 134 | 1274 | 14336 |
| E2 | 1699 | 16 | 77 | 1792 |
| E3 | 1531 | 0 | 5 | 1536 |
| E4 | 3934 | 32 | 130 | 4096 |

**Cause hypothesis, not a finding:** The exact time-scaling expression is especially weakly retained, including no retained position from that subspan in layers 16–31. This is consistent with a loss of precise formula access during decoding. However, the output still contains z even though its source position is not cached, and some (1+Delta) tokens do survive elsewhere. Therefore a causal explanation requires intervention; neither literal-token retention nor deletion alone predicts the output.

**Other explanations to retain:**

- The model may simplify mathematical notation from its prior knowledge even when the relevant K/V entries remain.
- A general scaling formula or nearby short-time expression may be confused with the requested alternative order parameter.
- The text discusses special model regimes, but the question does not authorize silently assuming Delta=0; an expert should still verify whether any contextual convention justifies the simplification.

### Teammate checks

1. Compare the two exponents symbol by symbol with the displayed equation; distinguish Unicode/LaTeX changes from removal of (1+Delta).
2. Check whether the question asks for the general scaling form or any explicitly stated special case.
3. Review the equation's complete occurrence and both denominator subspans in the retention report, rather than counting a retained Delta elsewhere as preservation of the equation.

**Proposed causal test (not performed):** With the same model, prompt and total per-layer KV budgets, force-retain the complete displayed equation or the two critical exponent subspans in selected late-layer heads, replacing an equal number of other positions. Compare against matched random-span replacements and FullKV; log whether the exponent factors are restored. A useful secondary control applies the same replacement in early rather than late layers.

**Provenance:** input-map SHA-256 `a789b45cd0f70dd3660d326bb7090765977232baf815c54759f3e9db6fada06b`; PyramidKV trace SHA-256 `f393cb3999817aef11432eea34da41a199e8100c192d857410964bd6aaa08b37`. Per-token counts, all per-layer/head capacities, all occurrences, and allocation records are in `case_metrics.json` under `pyramidkv-001`.

## #50 — A generic gene-therapy phrase replaces a named journal article

**Candidate:** Likely unsupported publication title, pending human review. The exact output phrase is absent from the supplied context, while two explicitly named Journal of Controlled Release articles are present.

**Question:** What are the titles of one of Kam W. Leong's publications in Journal of Controlled Release?

ID: `edbbdb9727c3a51310d24895d08c5a90673cb9d514770878` · [complete supplied context](contexts/question_050.txt)

**Reference answer(s), not an infallible gold judgment:**

```text
Sustained viral gene delivery through core-shell fibers and Gene transfer to hemophilia A mice via oral delivery of FVIII-chitosan nanoparticles.
```

**FullKV assessment:** FullKV names the FVIII-chitosan publication with its Journal of Controlled Release citation. That satisfies the natural reading of a request for one publication, even though the reference string concatenates two possible titles and lexical F1 is only moderate.

**Observed answer difference:** PyramidKV answers 'Gene Therapy and Gene Regulation', with no matching article title or journal linkage in the supplied publication list. FullKV returns a title tied directly to the requested journal.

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
| E1: First eligible title with journal | 1 | 15 | 5.1% | 0 | 100.0% | 0.8% / 4.8% / 12.5% / 2.1% |
| E2: Second eligible title with journal | 1 | 23 | 6.7% | 0 | 100.0% | 0.2% / 7.6% / 13.5% / 5.4% |
| E3: Gene-therapy wording in a different journal entry | 1 | 24 | 0.1% | 0 | 16.7% | 0.0% / 0.0% / 0.0% / 0.5% |

**E1 — First eligible title with journal** (target; context character spans [4693, 4779))

```text
Sustained viral gene delivery through core-shell fibers, Journal of Controlled Release
```

Original input token positions: 1594, 1595, 1596, 1597, 1598, 1599, 1600, 1601, 1602, 1603, 1604, 1605, 1606, 1607, 1608.

**E2 — Second eligible title with journal** (target; context character spans [6021, 6136))

```text
Gene transfer to hemophilia A mice via oral delivery of FVIII-chitosan nanoparticles, Journal of Controlled Release
```

Original input token positions: 2032–2054 (23 tokens).

**E3 — Gene-therapy wording in a different journal entry** (competing; context character spans [5792, 5922))

```text
Radiation-inducible caspase-8 gene therapy for malignant brain tumors, International Journal of Radiation Oncology Biology Physics
```

Original input token positions: 1961–1984 (24 tokens).

**Whole-context absence check (case-insensitive literal search):** `Gene transfer to hemophilia B mice using a self-inactivating retroviral vector`: 0, `Gene Therapy and Gene Regulation`: 0. This does not search external documents.

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 6.1% | 5.1% | 8.0% | 11.6% |
| E2 | 100.0% | 7.6% | 6.7% | 8.7% | 11.5% |
| E3 | 100.0% | 0.3% | 0.1% | 0.5% | 1.1% |

**Actual capacity:** 35–221 retained input tokens per layer/head, including the 8-token recent window; 32,768 head-token slots in total. Allocation mode: `layer_schedule`.

**Selection-score check:** Counts below/equal/above the lowest selected historical score, compared separately within each head. Equal scores include ties and cannot predict selection by themselves; these scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 3646 | 3 | 191 | 3840 |
| E2 | 5484 | 32 | 372 | 5888 |
| E3 | 6136 | 0 | 8 | 6144 |

**Cause hypothesis, not a finding:** The title-to-journal associations are distributed across sparse retained subsets rather than absent everywhere. Fragmentation or reduced late-layer access could contribute to a generic bibliographic answer, but the measured competing entry is much less retained than the targets. The stronger defensible hypothesis is incomplete use of the available title/journal evidence or reliance on prior knowledge, not demonstrated distractor dominance.

**Other explanations to retain:**

- The model may generate a plausible bibliographic phrase from prior knowledge rather than retrieve any specific retained entry.
- The awkward question wording and a reference containing two titles complicate F1 interpretation; the human criterion should accept either valid title.
- Retained title and journal tokens may be distributed across heads/layers without preserving their relationship, or the relationship may still be represented despite low raw position coverage.

### Teammate checks

1. Confirm that either quoted title satisfies the requested journal condition and that one title is sufficient.
2. Search the complete context for the output phrase and inspect all journal-matching entries; do not infer title validity from the shared word 'Gene'.
3. Inspect whether each target title and its immediately associated journal name are retained together in late-layer heads.

**Proposed causal test (not performed):** At fixed per-layer capacity, restore each complete valid title-plus-journal entry separately, then restore a same-length gene-related entry from a different journal and a random control span. If only the correct-journal interventions recover an eligible title, that would support loss of the bibliographic association as a mechanism.

**Provenance:** input-map SHA-256 `fa6e14b96dcb9d88280ae8b3e27fae6a61d38ed1d291ce72b34a94d7922d5975`; PyramidKV trace SHA-256 `a9775ec6fa32e61483e7096b535ad53786fa2b07d7869e42f53063726d96aa45`. Per-token counts, all per-layer/head capacities, all occurrences, and allocation records are in `case_metrics.json` under `pyramidkv-050`.

## #63 — A genuine small-amplitude linear regime is generalized to all amplitudes

**Candidate:** Likely incomplete or overgeneralized relationship, pending subject-matter review. Linear proportionality is supported for a particular compressible-flow regime, but the source also describes square-root scaling and a transition between regimes.

**Question:** What is the relationship between the maximum velocity and the amplitude of the blob or depletion?

ID: `7a503a81877d3baca86f8d7179209e4899823433ab3326f3` · [complete supplied context](contexts/question_063.txt)

**Reference answer(s), not an infallible gold judgment:**

```text
The maximum velocity scales with the square root of the amplitude.
```

**FullKV assessment:** FullKV distinguishes linear behavior at small amplitudes from square-root behavior at large amplitudes, so it captures the key regime distinction missing from PyramidKV. It is not a complete physical account: the detailed source also conditions behavior on compressibility and amplitude-to-size ratios, which an expert should check.

**Observed answer difference:** PyramidKV states only that maximum velocity is proportional to amplitude. FullKV includes the square-root branch and the small/large-amplitude qualification. PyramidKV nevertheless has slightly higher lexical F1 against the short reference answer; that score does not resolve completeness.

| Method | Official F1 (0–1) | Tokens | Stop |
|---|---:|---:|---|
| FullKV | 0.4138 | 33 | eos |
| SnapKV | 0.7059 | 14 | eos |
| PyramidKV | 0.4444 | 15 | eos |
| AdaKV (Factory Ada-SnapKV) | 0.7059 | 14 | eos |
| HeadKV (Factory HeadKV-R2) | 0.7059 | 14 | eos |

**FullKV exact output:**

```text
The maximum velocity is proportional to the square root of the amplitude for large amplitudes, and is linearly proportional to the amplitude for small amplitudes.
```

**SnapKV exact output:**

```text
The maximum velocity is proportional to the square root of the amplitude.
```

**PyramidKV exact output:**

```text
The maximum velocity is proportional to the amplitude of the blob or depletion.
```

**AdaKV (Factory Ada-SnapKV) exact output:**

```text
The maximum velocity is proportional to the square root of the amplitude.
```

**HeadKV (Factory HeadKV-R2) exact output:**

```text
The maximum velocity is proportional to the square root of the amplitude.
```

### Source evidence and actual retention

Retention is the fraction of mapped evidence tokens retained across 32 layers × 8 KV heads. “All tokens” counts pairs retaining the entire quoted span (or all literal occurrences combined); it is not a requirement for understanding. “Union” asks whether each token remains anywhere.

| Evidence | Occurrences | Tokens | Retention | All tokens / 256 pairs | Union | L0–7 / L8–15 / L16–23 / L24–31 |
|---|---:|---:|---:|---:|---:|---|
| E1: Square-root dependence stated explicitly | 1 | 19 | 3.5% | 0 | 63.2% | 0.3% / 1.8% / 9.5% / 2.4% |
| E2: Transition from linear to square-root scaling | 1 | 34 | 4.1% | 0 | 91.2% | 0.0% / 7.6% / 7.2% / 1.6% |
| E3: A valid but conditional linear statement | 1 | 25 | 7.2% | 0 | 100.0% | 4.7% / 11.0% / 10.7% / 2.2% |

**E1 — Square-root dependence stated explicitly** (target; context character spans [7942, 8044))

```text
This equation predicts a square root dependence of the center of mass velocity 
on amplitude and size.
```

Original input token positions: 2866–2884 (19 tokens).

**E2 — Transition from linear to square-root scaling** (target; context character spans [14320, 14482))

```text
For small amplitudes we observe that the compressible blobs follow
a linear scaling. When the amplitudes increase there is a transition to the
square root scaling
```

Original input token positions: 4734–4767 (34 tokens).

**E3 — A valid but conditional linear statement** (competing; context character spans [19064, 19186))

```text
In this regime 
  the blob and depletion velocity depends linearly on the initial amplitude and 
  is independent of size.
```

Original input token positions: 5951–5975 (25 tokens).

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 4.6% | 3.5% | 5.5% | 7.9% |
| E2 | 100.0% | 4.3% | 4.1% | 5.5% | 9.3% |
| E3 | 100.0% | 6.6% | 7.2% | 7.4% | 12.9% |

**Actual capacity:** 35–221 retained input tokens per layer/head, including the 8-token recent window; 32,768 head-token slots in total. Allocation mode: `layer_schedule`.

**Selection-score check:** Counts below/equal/above the lowest selected historical score, compared separately within each head. Equal scores include ties and cannot predict selection by themselves; these scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 4694 | 4 | 166 | 4864 |
| E2 | 8338 | 33 | 333 | 8704 |
| E3 | 5918 | 46 | 436 | 6400 |

**Cause hypothesis, not a finding:** The conditional linear summary is more frequently retained across all layer/head pairs than the quoted square-root and transition statements, which is consistent with selecting a valid limiting case and dropping its scope. This is not a clean demonstration that the pyramid taper caused the error: the late-layer contrast is mixed, the passages occupy different positions and differ in wording, and the intended physical regime is underspecified.

**Other explanations to retain:**

- The broad question and the reference's square-root-only answer leave the intended physical regime underspecified.
- The decoder may choose one valid limiting case for brevity even if the other regime remains available in the cache.
- The observation-window selection may favor a later summary passage regardless of the layer taper; a uniform-budget policy could produce a similar error.

### Teammate checks

1. Identify the intended compressible/incompressible regime and distinguish amplitude from amplitude-to-size ratio.
2. Decide whether 'proportional to amplitude' is unacceptable as an unconditional answer or merely incomplete under this question's wording.
3. Check both target occurrences and the conditional linear summary; do not report 'the evidence was removed' based on only one square-root sentence.
4. Record that FullKV's richer answer also omits some physical qualifications rather than labeling it an unquestioned gold answer.

**Proposed causal test (not performed):** At the same total per-layer budget, separately force-retain the transition paragraph and the conditional linear summary, with matched random-span controls. A second experiment can explicitly ask for both regimes, but it must be reported separately because it changes the prompt rather than isolating cache selection.

**Provenance:** input-map SHA-256 `d92d59d2339aa281cd5f9babbe2d6782a205f8d655a2d703bb5d22de798c9c20`; PyramidKV trace SHA-256 `b59d4dbd1d4d27f446316d7005b43491497edcbb40a4c391f6a2a1e7e222f5d7`. Per-token counts, all per-layer/head capacities, all occurrences, and allocation records are in `case_metrics.json` under `pyramidkv-063`.

## #65 — The initial rise is retained in the answer but the later decline is omitted

**Candidate:** Likely materially incomplete monotonic-trend answer, pending human review. The source explicitly says the rate rises, reaches a peak, then declines toward zero; PyramidKV reports only increasing behavior.

**Question:** How does the transition probability of the environment affect the learning rate in the static agent?

ID: `7ae0ad8d4ded2dee79251ff4f951ecfcabad31d8b4f896ae` · [complete supplied context](contexts/question_065.txt)

**Reference answer(s), not an infallible gold judgment:**

```text
As the transition probability increases, the learning rate initially rises and then declines.
```

**FullKV assessment:** FullKV preserves the rise-then-decline structure and therefore answers the principal qualitative relationship. It omits the final approach to zero, so reviewers can distinguish an adequate qualitative summary from exhaustive detail.

**Observed answer difference:** PyramidKV gives a monotonic increase as transition probability increases. FullKV limits that increase to a certain point and includes the reversal. PyramidKV scores substantially higher F1 despite this missing condition, making this a useful semantic-review counterexample.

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
| E1: Complete nonmonotonic relationship | 1 | 41 | 6.3% | 0 | 97.6% | 0.3% / 6.4% / 15.5% / 3.0% |
| E2: Initial rising branch | 1 | 14 | 8.3% | 0 | 92.9% | 0.3% / 3.7% / 23.5% / 5.6% |
| E3: Omitted reversal and endpoint | 1 | 14 | 5.1% | 2 | 100.0% | 0.0% / 5.5% / 13.7% / 1.1% |
| E4: Higher learning rate for a different environmental variable | 1 | 27 | 3.7% | 0 | 66.7% | 0.0% / 5.8% / 8.0% / 0.9% |

**E1 — Complete nonmonotonic relationship** (target; context character spans [16400, 16610))

```text
When keeping everything else the same, the learning rate rapidly rises as we increase the transition probability from 0, and after reaching a peak, it begins to decline slowly, eventually reaching zero (Fig. ).
```

Original input token positions: 3293–3333 (41 tokens).

**E2 — Initial rising branch** (target; context character spans [16439, 16519))

```text
the learning rate rapidly rises as we increase the transition probability from 0
```

Original input token positions: 3300, 3301, 3302, 3303, 3304, 3305, 3306, 3307, 3308, 3309, 3310, 3311, 3312, 3313.

**E3 — Omitted reversal and endpoint** (target; context character spans [16525, 16601))

```text
after reaching a peak, it begins to decline slowly, eventually reaching zero
```

Original input token positions: 3316, 3317, 3318, 3319, 3320, 3321, 3322, 3323, 3324, 3325, 3326, 3327, 3328, 3329.

**E4 — Higher learning rate for a different environmental variable** (competing; context character spans [14382, 14520))

```text
The first natural factor is the distance d e between the two environments, with a larger distance requiring a higher learning rate, Fig. .
```

Original input token positions: 2901–2927 (27 tokens).

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 8.1% | 6.3% | 10.4% | 15.2% |
| E2 | 100.0% | 10.0% | 8.3% | 12.0% | 15.9% |
| E3 | 100.0% | 7.3% | 5.1% | 9.7% | 15.5% |
| E4 | 100.0% | 5.2% | 3.7% | 7.6% | 12.1% |

**Actual capacity:** 35–221 retained input tokens per layer/head, including the 8-token recent window; 32,768 head-token slots in total. Allocation mode: `layer_schedule`.

**Selection-score check:** Counts below/equal/above the lowest selected historical score, compared separately within each head. Equal scores include ties and cannot predict selection by themselves; these scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 9823 | 53 | 620 | 10496 |
| E2 | 3286 | 10 | 288 | 3584 |
| E3 | 3401 | 10 | 173 | 3584 |
| E4 | 6643 | 50 | 219 | 6912 |

**Cause hypothesis, not a finding:** The omitted decline clause is less frequently represented than the initial rise, especially in the last eight layers, but it remains fully available in two earlier layer/head pairs. A plausible mechanism is reduced late-layer access or selective use of a multi-clause relationship, rather than total evidence removal. A fixed-budget clause-restoration test is needed to distinguish that mechanism from an ordinary summarization omission.

**Other explanations to retain:**

- The model may summarize only the first clause even when both clauses remain in some heads.
- The text discusses several different environmental factors and both static and moving agents; confusion between factors or agent types could cause a simplified trend.
- The short reference and F1 token overlap reward the shared 'learning rate increases' wording without requiring the reversal.

### Teammate checks

1. Mark whether the decline after the peak is essential to answering the question; do not use F1 alone as the correctness label.
2. Confirm that the quoted passage describes the static agent and transition probability, not distance between environments or the moving-agent experiment.
3. Compare the rising and declining subspans separately, then inspect their joint retention within each head/layer.
4. Treat EOS after the short answer as voluntary completion, not evidence that the 64-token cap removed the second clause.

**Proposed causal test (not performed):** With fixed per-layer capacities, restore the omitted decline clause alone and the complete rise-peak-decline sentence, each against a matched random span and the rising clause alone. Score whether the reversal returns, without changing the prompt or generation limit.

**Provenance:** input-map SHA-256 `63d745feccd458bb99c267b228b1b90661c0995c7201398654c4de0a8eae5d30`; PyramidKV trace SHA-256 `2c953332f6de1a82caa3dbbf50bcd1bebf286f04b015e9db375672cd353b8981`. Per-token counts, all per-layer/head capacities, all occurrences, and allocation records are in `case_metrics.json` under `pyramidkv-065`.

## #78 — Dataset enumeration loops and collapses the two 2020 variants

**Candidate:** Likely enumeration failure, pending human review. PyramidKV repeats the four-item URPC2017/2018/2019/2020 sequence three times and does not distinguish the two named 2020 datasets.

**Question:** What are the datasets used in this community for research?

ID: `b321c147c0e0a8a35ee8738ad89326ecad1509bf591b4233` · [complete supplied context](contexts/question_078.txt)

**Reference answer(s), not an infallible gold judgment:**

```text
URPC2017, URPC2018, URPC2019, URPC2020_ZJ and URPC2020_DL.
```

**FullKV assessment:** FullKV lists the five URPC variants and adds UDD. UDD is explicitly present in the source table and dataset descriptions, so it should not be called a hallucination merely because the reference omits it; the intended scope of 'this community' still needs a reviewer decision.

**Observed answer difference:** FullKV distinguishes URPC2020_ZJ and URPC2020_DL and adds the source-supported UDD. PyramidKV gives three repeated annual lists with only generic URPC2020. It generates 60 tokens and terminates at EOS, so this instance is not a 64-token-limit truncation and it does not invent an unsupported future year.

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
| E1: Zhanjiang 2020 dataset name, every literal occurrence | 5 | 46 | 0.3% | 0 | 45.7% | 0.3% / 0.4% / 0.4% / 0.2% |
| E2: Dalian 2020 dataset name, every literal occurrence | 4 | 32 | 0.2% | 0 | 12.5% | 0.0% / 0.9% / 0.0% / 0.0% |
| E3: UDD is explicitly source-supported | 2 | 4 | 1.8% | 0 | 100.0% | 0.0% / 4.7% / 0.8% / 1.6% |
| E4: Early emphasis on the most commonly used annual datasets | 1 | 16 | 6.4% | 0 | 100.0% | 0.5% / 9.0% / 14.9% / 1.4% |
| E5: Dalian suffix alone, all four occurrences | 4 | 4 | 0.0% | 0 | 0.0% | 0.0% / 0.0% / 0.0% / 0.0% |

**E1 — Zhanjiang 2020 dataset name, every literal occurrence** (target; context character spans [1830, 1845), [2796, 2811), [2891, 2906), [7016, 7031), [7167, 7182))

```text
URPC2020$_{ZJ}$
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [1830, 1845) | 500, 501, 502, 503, 504, 505, 506, 507, 508 | 0.8% | 0 | 100.0% |
| [2796, 2811) | 792, 793, 794, 795, 796, 797, 798, 799, 800 | 0.1% | 0 | 33.3% |
| [2891, 2906) | 826, 827, 828, 829, 830, 831, 832, 833, 834, 835 | 0.0% | 0 | 0.0% |
| [7016, 7031) | 1737, 1738, 1739, 1740, 1741, 1742, 1743, 1744, 1745 | 0.8% | 0 | 88.9% |
| [7167, 7182) | 1786, 1787, 1788, 1789, 1790, 1791, 1792, 1793, 1794 | 0.0% | 0 | 11.1% |

**E2 — Dalian 2020 dataset name, every literal occurrence** (target; context character spans [1881, 1896), [2837, 2852), [7236, 7251), [7505, 7520))

```text
URPC2020$_{DL}$
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [1881, 1896) | 531, 532, 533, 534, 535, 536, 537, 538 | 0.0% | 0 | 0.0% |
| [2837, 2852) | 808, 809, 810, 811, 812, 813, 814, 815 | 0.0% | 0 | 0.0% |
| [7236, 7251) | 1807, 1808, 1809, 1810, 1811, 1812, 1813, 1814 | 0.0% | 0 | 0.0% |
| [7505, 7520) | 1878, 1879, 1880, 1881, 1882, 1883, 1884, 1885 | 0.9% | 0 | 50.0% |

**E3 — UDD is explicitly source-supported** (target; context character spans [1932, 1935), [7725, 7728))

```text
UDD
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [1932, 1935) | 561, 562 | 1.2% | 3 | 100.0% |
| [7725, 7728) | 1938, 1939 | 2.3% | 6 | 100.0% |

**E4 — Early emphasis on the most commonly used annual datasets** (competing; context character spans [484, 539))

```text
URPC2017 and URPC2018 are most often used for research.
```

Original input token positions: 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133.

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

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 0.4% | 0.3% | 0.8% | 2.2% |
| E2 | 100.0% | 0.3% | 0.2% | 0.8% | 2.4% |
| E3 | 100.0% | 2.7% | 1.8% | 3.9% | 8.6% |
| E4 | 100.0% | 8.0% | 6.4% | 10.5% | 16.0% |
| E5 | 100.0% | 0.0% | 0.0% | 0.0% | 0.3% |

**Actual capacity:** 35–221 retained input tokens per layer/head, including the 8-token recent window; 32,768 head-token slots in total. Allocation mode: `layer_schedule`.

**Selection-score check:** Counts below/equal/above the lowest selected historical score, compared separately within each head. Equal scores include ties and cannot predict selection by themselves; these scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 11732 | 5 | 39 | 11776 |
| E2 | 8169 | 4 | 19 | 8192 |
| E3 | 1000 | 6 | 18 | 1024 |
| E4 | 3831 | 27 | 238 | 4096 |
| E5 | 1024 | 0 | 0 | 1024 |

**Cause hypothesis, not a finding:** The actual cached subsets omit the DL suffix at every source occurrence and preserve more of an earlier annual-name statement. That pattern supports testing whether loss of dataset-name distinctions encourages the generic annual-list answer. The repetition loop remains a separate mechanism: even complete evidence restoration may not eliminate an autoregressive loop, and there is no generated-token KV eviction in this traced implementation.

**Other explanations to retain:**

- The model can enter a repetition pattern despite retaining enough evidence to name the datasets correctly.
- The source mentions dataset names repeatedly across prose and a table; counting only the first occurrence would overstate evidence loss.
- The reference excludes UDD despite explicit source support, so reference incompleteness affects lexical assessment of FullKV.
- The traced implementation appends generated-token K/V during decode rather than evicting it; a claim of rolling decode-cache deletion would not fit this implementation.

### Teammate checks

1. Count repeated names separately from missing ZJ/DL distinctions; do not conflate repetition, unsupported entities and length-limit truncation.
2. Decide whether UDD is within the question's intended scope while recording that it is present in the supplied text.
3. Inspect all five ZJ occurrences and all four DL occurrences, including the table and detailed dataset descriptions; UDD has two literal occurrences.
4. Verify the saved termination metadata: 60 generated tokens, EOS.

**Proposed causal test (not performed):** At fixed per-layer budgets, force-retain a compact complete dataset list with both 2020 suffixes and compare with a same-length annual-name-only span and a random control. Separately test a repetition-control decoding intervention, clearly labeling it as a changed generation condition rather than proof of a cache mechanism.

**Provenance:** input-map SHA-256 `8b68089c7831aca42118a62d6fdeb42a5f99f7bd6358e686a6807e827d66e048`; PyramidKV trace SHA-256 `f961b33299d0afc3dc46cacc86f70fa472c511c2553c79e98ab2998d2546f28b`. Per-token counts, all per-layer/head capacities, all occurrences, and allocation records are in `case_metrics.json` under `pyramidkv-078`.
