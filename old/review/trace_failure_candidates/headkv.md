# HeadKV (Factory HeadKV-R2): five failure candidates

Experiment `main_16mib_trace_20261103`. **AI selected these candidates. Human labels and causal explanations remain unverified.**

[Index and measurement definitions](README.md) · [Alignment correction](ALIGNMENT_CORRECTION.md) · [Machine-readable measurements](case_metrics.json)

Each # is the `evaluation_order` value in the new run. It is not a dataset row or an old pilot number. Each case assesses FullKV separately. All measurements below use the derived, byte-verified source mapping.

## #1: The scaling formula loses the anisotropic time exponent

**Candidate:** This is likely a mathematical error. Human confirmation is pending. The time argument changes from t/L_parallel^(z/(1+Delta)) to t/L_^z. This is a substantive change to the exponent, and it is separate from damaged subscripts or typesetting.

**Question:** What is the scaling form for the alternative order parameter O?

ID: `22034e095a602824678c4028e6f605919ce520270dc06089` · [complete supplied context](contexts/question_001.txt)

**Reference answer(s) (these can contain errors):**

```text
O(t, L_{\parallel}; S_\Delta) = L_{\parallel}^{-\beta/[\nu(1+\Delta)]} \tilde f_O(t/L_{\parallel}^{z/(1+\Delta)}; S_\Delta).
```

**FullKV assessment:** FullKV reproduces the displayed scaling form. The output includes the prefactor denominator nu(1+Delta) and the time exponent z/(1+Delta). The lexical F1 of FullKV is below 1, but this does not by itself imply a mathematical error.

**Observed answer difference:** HeadKV keeps the prefactor denominator nu(1+Delta). HeadKV drops /(1+Delta) from the time exponent and writes several subscripts as underscores. Evaluate the missing exponent factor separately from the notation damage.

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

Retention is the fraction of mapped evidence tokens that the cache retains across 32 layers × 8 KV heads. "All tokens" counts the pairs that retain the entire quoted span, or all literal occurrences combined. This count is not a requirement for understanding. "Union" checks whether each token remains in at least one pair.

| Evidence | Occurrences | Tokens | Retention | All tokens / 256 pairs | Union | L0–7 / L8–15 / L16–23 / L24–31 |
|---|---:|---:|---:|---:|---:|---|
| E1: Full displayed scaling form | 1 | 56 | 18.9% | 6 | 100.0% | 1.3% / 22.5% / 36.6% / 15.1% |
| E2: Critical time argument | 1 | 13 | 12.7% | 7 | 100.0% | 0.8% / 21.0% / 25.1% / 4.0% |
| E3: Prefactor retained in meaning by HeadKV | 1 | 17 | 19.5% | 23 | 100.0% | 1.3% / 19.9% / 40.1% / 16.5% |
| E4: Nearby short-time asymptotic expression | 1 | 16 | 13.9% | 10 | 100.0% | 1.7% / 14.2% / 27.8% / 12.0% |

**E1: Full displayed scaling form** (role: target, context character spans: [905, 1033))

```text
O (t, L_{\parallel} ; S_\Delta) = L_{\parallel}^{-\beta/[\nu(1+\Delta)]} \tilde f_O (t/L_{\parallel}^{z/(1+\Delta)} ; S_\Delta).
```

Original input token positions: 261–316 (56 tokens).

**E2: Critical time argument** (role: target, context character spans: [990, 1020))

```text
t/L_{\parallel}^{z/(1+\Delta)}
```

Original input token positions: 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311.

**E3: Prefactor retained in meaning by HeadKV** (role: target, context character spans: [939, 977))

```text
L_{\parallel}^{-\beta/[\nu(1+\Delta)]}
```

Original input token positions: 276–292 (17 tokens).

**E4: Nearby short-time asymptotic expression** (role: competing, context character spans: [1553, 1589))

```text
O \sim t^{\alpha} L_\parallel^{-1/2}
```

Original input token positions: 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477, 478, 479, 480, 481, 482.

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 11.9% | 9.4% | 13.9% | 18.9% |
| E2 | 100.0% | 4.0% | 2.5% | 4.7% | 12.7% |
| E3 | 100.0% | 12.3% | 10.2% | 14.1% | 19.5% |
| E4 | 100.0% | 4.8% | 3.4% | 7.9% | 13.9% |

**Actual capacity:** Each layer/head retains 10 to 736 input tokens, including the 8-token recent window. The total is 32,762 head-token slots. Allocation mode: `fixed_importance_table`.

**Selection-score check:** The table counts token/head pairs below, equal to, and above the lowest selected historical score. The comparison is separate for each head. Equal scores include ties, so they cannot predict selection by themselves. These scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 11614 | 53 | 2669 | 14336 |
| E2 | 2896 | 26 | 406 | 3328 |
| E3 | 3505 | 4 | 843 | 4352 |
| E4 | 3521 | 11 | 564 | 4096 |

**Cause hypothesis, not a finding:** The output loses the time-exponent factor, but six layer/head pairs retain the entire formula. Uneven head coverage, or a later failure to use the retained evidence, is plausible. The claim that the factor disappeared from every cache is false. The count difference from the prefactor is descriptive. It does not establish head relevance or causality.

**Other explanations to keep:**

- Formula transcription or decoding can fail even when some heads retain all relevant tokens.
- The malformed subscripts are partly a rendering problem. Count only algebraically meaningful changes as errors.
- Nearby asymptotic expressions could encourage a generic scaling answer. The observed output does not prove that the model copied any particular competing expression.

### Teammate checks

1. Render the source and both predictions in legible mathematical notation.
2. Check the exponent of L_parallel inside the scaling function independently of the outside prefactor.
3. Judge correctness for the general Delta in the source. Do not silently specialize Delta to zero.

**Proposed causal test (not performed):** In a separate diagnostic run, restore the critical time-argument K/V positions in the heads that dropped them. Keep total cache capacity fixed. Compare the result with an equal-sized irrelevant-position replacement and unchanged decoding. Measure the exponent in the generated answer, not only lexical F1. A successful rescue would support a causal contribution from those positions. It would not by itself identify the optimal head allocation.

**Provenance:** input-map SHA-256 `a789b45cd0f70dd3660d326bb7090765977232baf815c54759f3e9db6fada06b`. HeadKV (Factory HeadKV-R2) trace SHA-256 `0b2ada9380444d9641c5a95703cc90130da09eb6e9bff81b68cb759f62e6498a`. `case_metrics.json` stores per-token counts, all per-layer/head capacities, all occurrences, and allocation records under `headkv-001`.

## #34: The derivative loses trigonometric factors and the cube-root denominator

**Candidate:** This is likely a mathematical error in the nonzero branch. Human confirmation is pending. The change is more than missing LaTeX delimiters. HeadKV writes (6x^2+1)/(3x^2), which is not the displayed derivative.

**Question:** What is the correct expression for the derivative of the function?

ID: `101225d103936ad083c5da47c3dce73ce569b62cbaa093bd` · [complete supplied context](contexts/question_034.txt)

**Reference answer(s) (these can contain errors):**

```text
It depends on the value of x, either 0 or (6x^2cos(x^2)+sin(x^2))/(3(x^2)^(1/3)).
```

**FullKV assessment:** FullKV reproduces the correct nonzero branch, but it reaches the 64-token output limit before it completes the zero branch. It is an incomplete baseline and not a fully correct answer. The clean local contrast is the algebra in the nonzero branch. The truncation is a separate FullKV failure.

**Observed answer difference:** HeadKV completes the piecewise structure and correctly gives zero at x=0. HeadKV replaces cos(x^2) and sin(x^2) with constants or omissions, and it replaces cube_root(x^2) with x^2. FullKV retains those mathematical details in its emitted nonzero branch.

| Method | Official F1 (0–1) | Tokens | Stop |
|---|---:|---:|---|
| FullKV | 0.2500 | 64 | length_limit |
| SnapKV | 0.1818 | 58 | eos |
| PyramidKV | 0.1818 | 39 | eos |
| AdaKV (Factory Ada-SnapKV) | 0.1818 | 61 | eos |
| HeadKV (Factory HeadKV-R2) | 0.1818 | 60 | eos |

**FullKV exact output:**

```text
f'(x)  = 
    {
        \frac{6x^2\cos{\left(x^2\right)}+\sin{\left(x^2\right)}}{3\sqrt[3]{x^2}}, & \mbox{if } x \neq 0 \\ 
       
```

**SnapKV exact output:**

```text
f'(x) = 
\begin{cases} 
\frac{6x^2}{x^2+1} & \text{if } x \neq 0 \\ 
0 & \text{if } x = 0 
\end{cases}
```

**PyramidKV exact output:**

```text
f'(x)  = 
    {
    6x^2 + 2x - 3, if x ≠ 0
    0, if x = 0
```

**AdaKV (Factory Ada-SnapKV) exact output:**

```text
f'(x) = 
\begin{cases} 
\frac{6x^2+3}{x^2+1}, & \text{if } x \neq 0 \\ 
0, & \text{if } x = 0 
\end{cases}
```

**HeadKV (Factory HeadKV-R2) exact output:**

```text
f'(x) = 
begin{cases} 
\frac{6x^2+1}{3x^2}, & \mbox{if } x \neq 0 \\ 
0, & \mbox{if } x = 0 
end{cases}
```

### Source evidence and actual retention

Retention is the fraction of mapped evidence tokens that the cache retains across 32 layers × 8 KV heads. "All tokens" counts the pairs that retain the entire quoted span, or all literal occurrences combined. This count is not a requirement for understanding. "Union" checks whether each token remains in at least one pair.

| Evidence | Occurrences | Tokens | Retention | All tokens / 256 pairs | Union | L0–7 / L8–15 / L16–23 / L24–31 |
|---|---:|---:|---:|---:|---:|---|
| E1: Original function | 1 | 23 | 1.5% | 0 | 52.2% | 0.0% / 0.5% / 3.5% / 2.0% |
| E2: Correct final nonzero branch | 1 | 51 | 13.8% | 0 | 94.1% | 0.0% / 21.8% / 23.8% / 9.6% |
| E3: Earlier equivalent derivative expression | 1 | 30 | 1.3% | 0 | 56.7% | 0.0% / 1.8% / 2.1% / 1.2% |
| E4: Correct zero branch | 1 | 13 | 20.2% | 9 | 100.0% | 0.0% / 34.3% / 32.6% / 14.1% |
| E5: Derivative of a different function later in the source | 1 | 46 | 6.1% | 0 | 82.6% | 0.0% / 8.1% / 11.3% / 4.9% |
| E6: Earlier product-rule cosine term | 1 | 19 | 0.0% | 0 | 0.0% | 0.0% / 0.0% / 0.0% / 0.0% |
| E7: Cosine term in the derivation from the definition | 1 | 21 | 0.5% | 0 | 61.9% | 0.0% / 0.0% / 1.9% / 0.2% |

**E1: Original function** (role: target, context character spans: [2467, 2516))

```text
f\left(x\right)=\sqrt[3]{x}\sin{\left(x^2\right)}
```

Original input token positions: 505–527 (23 tokens).

**E2: Correct final nonzero branch** (role: target, context character spans: [8881, 8976))

```text
\frac{6x^2\cos{\left(x^2\right)}+\sin{\left(x^2\right)}}{3\sqrt[3]{x^2}}, & \mbox{if } x \neq 0
```

Original input token positions: 2555–2605 (51 tokens).

**E3: Earlier equivalent derivative expression** (role: target, context character spans: [3235, 3281))

```text
\frac{6x^2\cos{x^2}+\sin{x^2}}{3\sqrt[3]{x^2}}
```

Original input token positions: 778–807 (30 tokens).

**E4: Correct zero branch** (role: target, context character spans: [8981, 9002))

```text
0, & \mbox{if } x = 0
```

Original input token positions: 2608, 2609, 2610, 2611, 2612, 2613, 2614, 2615, 2616, 2617, 2618, 2619, 2620.

**E5: Derivative of a different function later in the source** (role: competing, context character spans: [9530, 9621))

```text
g'\left(x\right) = \frac{\cos{\left(x^2\right)}-6x^2\sin{\left(x^2\right)}}{3\sqrt[3]{x^2}}
```

Original input token positions: 2755–2800 (46 tokens).

**E6: Earlier product-rule cosine term** (role: target, context character spans: [3185, 3220))

```text
2x\cos{\left(x^2\right)}\sqrt[3]{x}
```

Original input token positions: 753–771 (19 tokens).

**E7: Cosine term in the derivation from the definition** (role: target, context character spans: [6713, 6755))

```text
2x\cos{\left(x^2\right)} \cdot \sqrt[3]{x}
```

Original input token positions: 1903–1923 (21 tokens).

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 0.2% | 0.1% | 0.6% | 1.5% |
| E2 | 100.0% | 8.2% | 6.4% | 9.8% | 13.8% |
| E3 | 100.0% | 0.1% | 0.1% | 0.2% | 1.3% |
| E4 | 100.0% | 15.0% | 12.2% | 17.0% | 20.2% |
| E5 | 100.0% | 2.3% | 1.8% | 3.1% | 6.1% |
| E6 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| E7 | 100.0% | 0.1% | 0.1% | 0.1% | 0.5% |

**Actual capacity:** Each layer/head retains 10 to 736 input tokens, including the 8-token recent window. The total is 32,762 head-token slots. Allocation mode: `fixed_importance_table`.

**Selection-score check:** The table counts token/head pairs below, equal to, and above the lowest selected historical score. The comparison is separate for each head. Equal scores include ties, so they cannot predict selection by themselves. These scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 5799 | 8 | 81 | 5888 |
| E2 | 11241 | 28 | 1787 | 13056 |
| E3 | 7583 | 2 | 95 | 7680 |
| E4 | 2647 | 15 | 666 | 3328 |
| E5 | 11049 | 15 | 712 | 11776 |
| E6 | 4864 | 0 | 0 | 4864 |
| E7 | 5347 | 0 | 29 | 5376 |

**Cause hypothesis, not a finding:** The nonzero expression has fragmented retention and corrupted algebra. The zero branch has broader retention and correct output. This is a testable association and not a complete causal account. Equivalent derivative terms can remain retained elsewhere, and HeadKV also omits factors whose evidence may remain. FullKV truncates independently, so this case cannot support a whole-answer success-versus-failure claim.

**Other explanations to keep:**

- Symbolic copying or decoding can introduce the wrong algebra even when the cache retains the evidence.
- The source contains multiple equivalent forms for f and a distinct example g. Evidence checks must include all relevant occurrences.
- FullKV truncation means that this example cannot establish that compression alone made the entire answer unacceptable.

### Teammate checks

1. Differentiate cube_root(x)*sin(x^2). Check the nonzero and zero branches separately.
2. Treat the missing backslash before begin/end as formatting. Treat the missing sine/cosine and the changed denominator as mathematical changes.
3. Label FullKV as incomplete because of length_limit. Do not mark it as fully correct.

**Proposed causal test (not performed):** First, compare the emitted nonzero branches under the original 64-token cap. Then run a separately labeled longer-cap diagnostic for both methods to isolate baseline truncation. For a retention test, restore the critical sine, cosine, and cube-root positions at fixed HeadKV capacity. Include each equivalent source occurrence, and compare against a matched irrelevant-position control. Do not overwrite the audited outputs.

**Provenance:** input-map SHA-256 `67e243ed51a877056a58da067573a3d9fef085a4533398f03a848f7d51fe1966`. HeadKV (Factory HeadKV-R2) trace SHA-256 `bcd85f09481ba6a36fda630d330c24dca5b94808bffe5c425b84b7bcfba68e1f`. `case_metrics.json` stores per-token counts, all per-layer/head capacities, all occurrences, and allocation records under `headkv-034`.

## #50: The publication title changes the disease subtype and delivery mechanism

**Candidate:** This is likely an unsupported bibliographic answer. Human confirmation is pending. The HeadKV title does not occur in the supplied context. It changes hemophilia A to B and changes the stated delivery mechanism.

**Question:** What are the titles of one of Kam W. Leong's publications in Journal of Controlled Release?

ID: `edbbdb9727c3a51310d24895d08c5a90673cb9d514770878` · [complete supplied context](contexts/question_050.txt)

**Reference answer(s) (these can contain errors):**

```text
Sustained viral gene delivery through core-shell fibers and Gene transfer to hemophilia A mice via oral delivery of FVIII-chitosan nanoparticles.
```

**FullKV assessment:** FullKV gives one actual Journal of Controlled Release title from the bibliography. The question asks for one publication, so FullKV does not need to list both titles in the reference answer.

**Observed answer difference:** FullKV names oral delivery of FVIII-chitosan nanoparticles to hemophilia A mice. HeadKV instead names hemophilia B mice and a self-inactivating retroviral vector. The context does not state these.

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

Retention is the fraction of mapped evidence tokens that the cache retains across 32 layers × 8 KV heads. "All tokens" counts the pairs that retain the entire quoted span, or all literal occurrences combined. This count is not a requirement for understanding. "Union" checks whether each token remains in at least one pair.

| Evidence | Occurrences | Tokens | Retention | All tokens / 256 pairs | Union | L0–7 / L8–15 / L16–23 / L24–31 |
|---|---:|---:|---:|---:|---:|---|
| E1: Correct title and journal selected by FullKV | 1 | 23 | 11.5% | 2 | 100.0% | 0.2% / 11.2% / 25.1% / 9.4% |
| E2: Other valid title and journal | 1 | 15 | 11.6% | 7 | 100.0% | 0.3% / 13.0% / 24.5% / 8.8% |
| E3: A competing title contains controlled release but has a different journal | 1 | 23 | 1.7% | 0 | 78.3% | 0.0% / 3.5% / 2.4% / 0.8% |
| E4: Nearby gene-delivery topic in a different publication | 1 | 14 | 1.6% | 0 | 100.0% | 0.8% / 2.7% / 2.1% / 0.8% |

**E1: Correct title and journal selected by FullKV** (role: target, context character spans: [6021, 6136))

```text
Gene transfer to hemophilia A mice via oral delivery of FVIII-chitosan nanoparticles, Journal of Controlled Release
```

Original input token positions: 2032–2054 (23 tokens).

**E2: Other valid title and journal** (role: target, context character spans: [4693, 4779))

```text
Sustained viral gene delivery through core-shell fibers, Journal of Controlled Release
```

Original input token positions: 1594, 1595, 1596, 1597, 1598, 1599, 1600, 1601, 1602, 1603, 1604, 1605, 1606, 1607, 1608.

**E3: A competing title contains controlled release but has a different journal** (role: competing, context character spans: [12906, 13000))

```text
Controlled release of heparin from poly(epsilon-caprolactone) electrospun fibers, Biomaterials
```

Original input token positions: 4350–4372 (23 tokens).

**E4: Nearby gene-delivery topic in a different publication** (role: competing, context character spans: [13068, 13157))

```text
Natural polymers for gene delivery and tissue engineering, Advanced Drug Delivery Reviews
```

Original input token positions: 4410, 4411, 4412, 4413, 4414, 4415, 4416, 4417, 4418, 4419, 4420, 4421, 4422, 4423.

**Whole-context absence check (case-insensitive literal search):** `Gene transfer to hemophilia B mice using a self-inactivating retroviral vector`: 0, `Gene Therapy and Gene Regulation`: 0. This check does not search external documents.

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 7.6% | 6.7% | 8.7% | 11.5% |
| E2 | 100.0% | 6.1% | 5.1% | 8.0% | 11.6% |
| E3 | 100.0% | 1.2% | 2.6% | 0.8% | 1.7% |
| E4 | 100.0% | 1.5% | 2.6% | 1.3% | 1.6% |

**Actual capacity:** Each layer/head retains 10 to 736 input tokens, including the 8-token recent window. The total is 32,762 head-token slots. Allocation mode: `fixed_importance_table`.

**Selection-score check:** The table counts token/head pairs below, equal to, and above the lowest selected historical score. The comparison is separate for each head. Equal scores include ties, so they cannot predict selection by themselves. These scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 5200 | 17 | 671 | 5888 |
| E2 | 3393 | 0 | 447 | 3840 |
| E3 | 5784 | 5 | 99 | 5888 |
| E4 | 3524 | 3 | 57 | 3584 |

**Cause hypothesis, not a finding:** The invented title occurs even though the cache holds complete retained copies of two valid title-journal associations. The next hypothesis is a failure to use retained evidence, or generation from topical priors, rather than total deletion of the requested publication. Fixed unequal capacities may affect where the cache represents the evidence. These counts do not identify the heads that the answer uses.

**Other explanations to keep:**

- Some layer/head pairs retain the correct title-journal spans intact. This rules out total evidence deletion for these quoted spans.
- The model may generate a plausible title from prior knowledge even when the cache retains the source details.
- One valid title is sufficient. The two-title reference can penalize a semantically adequate single-title answer.
- Many nearby gene-delivery publications create competition. None of the quoted distractors directly explains the full invented retroviral title.

### Teammate checks

1. Check the exact title and the Journal of Controlled Release association against the supplied bibliography.
2. Check that one correct title satisfies the wording of the question.
3. Mark the disease subtype change and the delivery mechanism change separately. Do not accept topical similarity as title identity.

**Proposed causal test (not performed):** Restore the positions for each valid title together with its journal association at unchanged HeadKV capacity. Compare the result with an equal-sized distractor restoration. A second diagnostic can require verbatim title extraction. That diagnostic changes the prompt, so report it separately from the original task.

**Provenance:** input-map SHA-256 `fa6e14b96dcb9d88280ae8b3e27fae6a61d38ed1d291ce72b34a94d7922d5975`. HeadKV (Factory HeadKV-R2) trace SHA-256 `17734347f918a7285fc18efe2fb56626432624e9aa47016d4175699f4444f749`. `case_metrics.json` stores per-token counts, all per-layer/head capacities, all occurrences, and allocation records under `headkv-050`.

## #65: A non-monotonic learning-rate response becomes a monotonic increase

**Candidate:** This is likely an incomplete or misleading answer. Human confirmation is pending. The answer states only the initial increase. It omits the decline after the peak, and the full static-agent relationship requires that decline.

**Question:** How does the transition probability of the environment affect the learning rate in the static agent?

ID: `7ae0ad8d4ded2dee79251ff4f951ecfcabad31d8b4f896ae` · [complete supplied context](contexts/question_065.txt)

**Reference answer(s) (these can contain errors):**

```text
As the transition probability increases, the learning rate initially rises and then declines.
```

**FullKV assessment:** FullKV includes the initial increase, a turning point, and the later decline. This matches the static-agent discussion.

**Observed answer difference:** HeadKV says that learning rate increases with transition probability and gives no range restriction. FullKV explicitly limits that trend and includes the reversal.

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

Retention is the fraction of mapped evidence tokens that the cache retains across 32 layers × 8 KV heads. "All tokens" counts the pairs that retain the entire quoted span, or all literal occurrences combined. This count is not a requirement for understanding. "Union" checks whether each token remains in at least one pair.

| Evidence | Occurrences | Tokens | Retention | All tokens / 256 pairs | Union | L0–7 / L8–15 / L16–23 / L24–31 |
|---|---:|---:|---:|---:|---:|---|
| E1: Complete static-agent relationship | 1 | 41 | 15.2% | 7 | 100.0% | 0.2% / 15.0% / 34.1% / 11.4% |
| E2: Critical reversal clause | 1 | 14 | 15.5% | 22 | 100.0% | 0.0% / 17.9% / 33.7% / 10.3% |
| E3: Explanation limited to the rising regime | 1 | 32 | 3.0% | 0 | 59.4% | 0.0% / 4.1% / 6.0% / 2.1% |
| E4: Moving-agent relationship must not replace the static-agent result | 1 | 21 | 23.8% | 34 | 100.0% | 0.5% / 29.5% / 44.0% / 21.3% |

**E1: Complete static-agent relationship** (role: target, context character spans: [16400, 16610))

```text
When keeping everything else the same, the learning rate rapidly rises as we increase the transition probability from 0, and after reaching a peak, it begins to decline slowly, eventually reaching zero (Fig. ).
```

Original input token positions: 3293–3333 (41 tokens).

**E2: Critical reversal clause** (role: target, context character spans: [16525, 16601))

```text
after reaching a peak, it begins to decline slowly, eventually reaching zero
```

Original input token positions: 3316, 3317, 3318, 3319, 3320, 3321, 3322, 3323, 3324, 3325, 3326, 3327, 3328, 3329.

**E3: Explanation limited to the rising regime** (role: competing, context character spans: [16870, 17047))

```text
As the rate of environmental transition increases, faster learning is required to speed up convergence in order to exploit the (comparatively shorter) stays in each environment.
```

Original input token positions: 3380–3411 (32 tokens).

**E4: Moving-agent relationship must not replace the static-agent result** (role: competing, context character spans: [22289, 22394))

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

**Actual capacity:** Each layer/head retains 10 to 736 input tokens, including the 8-token recent window. The total is 32,762 head-token slots. Allocation mode: `fixed_importance_table`.

**Selection-score check:** The table counts token/head pairs below, equal to, and above the lowest selected historical score. The comparison is separate for each head. Equal scores include ties, so they cannot predict selection by themselves. These scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 8893 | 37 | 1566 | 10496 |
| E2 | 3026 | 14 | 544 | 3584 |
| E3 | 7944 | 0 | 248 | 8192 |
| E4 | 4083 | 27 | 1266 | 5376 |

**Cause hypothesis, not a finding:** The answer ignores a reversal clause that 22 layer/head pairs retain intact. Better hypotheses than total deletion are over-short summarization, failure to use retained qualifications, or interference between related agent and parameter discussions. The moving-agent decrease has high retention. This is a competing-context observation, not proof that it caused an increasing answer.

**Other explanations to keep:**

- 22 layer/head pairs retain the reversal intact. The observed trace contradicts a complete-loss explanation.
- The model may overcompress a non-monotonic relationship into a short answer even when the cache retains the reversal.
- The source separately discusses environmental distance and moving agents, so parameter confusion and agent-type confusion are alternatives.
- A lexical F1 that rewards the shared increase phrase does not establish completeness.

### Teammate checks

1. Check that the question concerns the static agent and transition probability, not environmental distance or the moving agent.
2. Decide whether the unqualified claim of increase is misleading when the source explicitly describes a later decrease.
3. Require both regimes when you assign a complete-correct label.

**Proposed causal test (not performed):** At fixed HeadKV capacity, restore the reversal clause. Compare the result with a matched restoration of the rising-regime explanation and an irrelevant passage. Score whether the answer includes both regimes. Keep a source-only clarification prompt as a separate diagnostic, because it changes the task instructions.

**Provenance:** input-map SHA-256 `63d745feccd458bb99c267b228b1b90661c0995c7201398654c4de0a8eae5d30`. HeadKV (Factory HeadKV-R2) trace SHA-256 `e23204f974700057b4ea3c483e372628772a088e02069551ee0caaf9bd3c2d0d`. `case_metrics.json` stores per-token counts, all per-layer/head capacities, all occurrences, and allocation records under `headkv-065`.

## #78: Repeated URPC2020 collapses two datasets and uses all of the answer budget

**Candidate:** This is likely an incomplete and degenerate enumeration. Human confirmation is pending. HeadKV repeats a real year label and does not distinguish URPC2020_ZJ from URPC2020_DL. Do not describe the year 2020 itself as invented.

**Question:** What are the datasets used in this community for research?

ID: `b321c147c0e0a8a35ee8738ad89326ecad1509bf591b4233` · [complete supplied context](contexts/question_078.txt)

**Reference answer(s) (these can contain errors):**

```text
URPC2017, URPC2018, URPC2019, URPC2020_ZJ and URPC2020_DL.
```

**FullKV assessment:** FullKV distinguishes the five URPC dataset versions and also lists UDD. The source table and dataset section explicitly contain UDD. The reference answer omits UDD, but this alone is not evidence that FullKV hallucinated it. A reviewer should judge whether the question scope permits this additional source-supported dataset.

**Observed answer difference:** HeadKV starts with URPC2017, URPC2018, and URPC2019. It then repeats unsuffixed URPC2020 until the 64-token limit. FullKV keeps the ZJ/DL distinction and emits a finite list.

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

Retention is the fraction of mapped evidence tokens that the cache retains across 32 layers × 8 KV heads. "All tokens" counts the pairs that retain the entire quoted span, or all literal occurrences combined. This count is not a requirement for understanding. "Union" checks whether each token remains in at least one pair.

| Evidence | Occurrences | Tokens | Retention | All tokens / 256 pairs | Union | L0–7 / L8–15 / L16–23 / L24–31 |
|---|---:|---:|---:|---:|---:|---|
| E1: All literal occurrences of the Zhanjiang dataset label | 5 | 46 | 2.2% | 0 | 73.9% | 0.0% / 1.9% / 5.4% / 1.5% |
| E2: All literal occurrences of the Dalian dataset label | 4 | 32 | 2.4% | 0 | 56.2% | 0.0% / 3.4% / 5.4% / 0.7% |
| E3: Explanation of the two releases | 1 | 41 | 1.0% | 0 | 58.5% | 0.0% / 2.0% / 1.9% / 0.0% |
| E4: UDD is explicitly a source dataset | 1 | 17 | 3.9% | 0 | 100.0% | 0.0% / 8.7% / 6.0% / 0.9% |
| E5: Generic contest wording without dataset suffixes | 1 | 15 | 1.8% | 0 | 100.0% | 0.0% / 2.0% / 5.3% / 0.0% |
| E6: Dalian suffix alone, all four occurrences | 4 | 4 | 0.3% | 0 | 25.0% | 0.0% / 0.8% / 0.4% / 0.0% |

**E1: All literal occurrences of the Zhanjiang dataset label** (role: target, context character spans: [1830, 1845), [2796, 2811), [2891, 2906), [7016, 7031), [7167, 7182))

```text
URPC2020$_{ZJ}$
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [1830, 1845) | 500, 501, 502, 503, 504, 505, 506, 507, 508 | 5.9% | 4 | 100.0% |
| [2796, 2811) | 792, 793, 794, 795, 796, 797, 798, 799, 800 | 0.3% | 0 | 77.8% |
| [2891, 2906) | 826, 827, 828, 829, 830, 831, 832, 833, 834, 835 | 0.0% | 0 | 0.0% |
| [7016, 7031) | 1737, 1738, 1739, 1740, 1741, 1742, 1743, 1744, 1745 | 3.5% | 0 | 100.0% |
| [7167, 7182) | 1786, 1787, 1788, 1789, 1790, 1791, 1792, 1793, 1794 | 1.6% | 0 | 100.0% |

**E2: All literal occurrences of the Dalian dataset label** (role: target, context character spans: [1881, 1896), [2837, 2852), [7236, 7251), [7505, 7520))

```text
URPC2020$_{DL}$
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [1881, 1896) | 531, 532, 533, 534, 535, 536, 537, 538 | 4.0% | 1 | 100.0% |
| [2837, 2852) | 808, 809, 810, 811, 812, 813, 814, 815 | 0.5% | 0 | 62.5% |
| [7236, 7251) | 1807, 1808, 1809, 1810, 1811, 1812, 1813, 1814 | 0.0% | 0 | 0.0% |
| [7505, 7520) | 1878, 1879, 1880, 1881, 1882, 1883, 1884, 1885 | 5.0% | 0 | 62.5% |

**E3: Explanation of the two releases** (role: target, context character spans: [7167, 7302))

```text
URPC2020$_{ZJ}$ means the dataset released in the first URPC2020 and URPC2020$_{DL}$ means the dataset released in the second URPC2020.
```

Original input token positions: 1786–1826 (41 tokens).

**E4: UDD is explicitly a source dataset** (role: target, context character spans: [1932, 1957))

```text
UDD&1,827&400&3&84\%&2020
```

Original input token positions: 561–577 (17 tokens).

**E5: Generic contest wording without dataset suffixes** (role: competing, context character spans: [7034, 7080))

```text
From 2020, the URPC will be held twice a year.
```

Original input token positions: 1747, 1748, 1749, 1750, 1751, 1752, 1753, 1754, 1755, 1756, 1757, 1758, 1759, 1760, 1761.

**E6: Dalian suffix alone, all four occurrences** (role: target, context character spans: [1892, 1894), [2848, 2850), [7247, 7249), [7516, 7518))

```text
DL
```

| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |
|---|---|---:|---:|---:|
| [1892, 1894) | 537 | 1.2% | 3 | 100.0% |
| [2848, 2850) | 814 | 0.0% | 0 | 0.0% |
| [7247, 7249) | 1813 | 0.0% | 0 | 0.0% |
| [7516, 7518) | 1884 | 0.0% | 0 | 0.0% |

**Same evidence, all methods:**

| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| E1 | 100.0% | 0.4% | 0.3% | 0.8% | 2.2% |
| E2 | 100.0% | 0.3% | 0.2% | 0.8% | 2.4% |
| E3 | 100.0% | 0.2% | 0.2% | 0.2% | 1.0% |
| E4 | 100.0% | 0.8% | 0.7% | 1.4% | 3.9% |
| E5 | 100.0% | 0.5% | 0.4% | 0.2% | 1.8% |
| E6 | 100.0% | 0.0% | 0.0% | 0.0% | 0.3% |

**Actual capacity:** Each layer/head retains 10 to 736 input tokens, including the 8-token recent window. The total is 32,762 head-token slots. Allocation mode: `fixed_importance_table`.

**Selection-score check:** The table counts token/head pairs below, equal to, and above the lowest selected historical score. The comparison is separate for each head. Equal scores include ties, so they cannot predict selection by themselves. These scores are not causal influence measures.

| Evidence | Below | Equal | Above | Compared token/head pairs |
|---|---:|---:|---:|---:|
| E1 | 11512 | 5 | 259 | 11776 |
| E2 | 7998 | 0 | 194 | 8192 |
| E3 | 10392 | 0 | 104 | 10496 |
| E4 | 4177 | 7 | 168 | 4352 |
| E5 | 3770 | 0 | 70 | 3840 |
| E6 | 1021 | 0 | 3 | 1024 |

**Cause hypothesis, not a finding:** Low and fragmented retention of repeated dataset distinctions is consistent with difficulty in enumerating the releases. Intact table names remain retained, so total label deletion is false. The repetitive decoding loop and the original 64-token cap are separate mechanisms to investigate. A fixed-capacity evidence rescue can test whether broader access to distinguishing context improves the list. A larger generation cap may only prolong repetition.

**Other explanations to keep:**

- Some pairs retain both dataset names as intact table occurrences, even though other repetitions and explanation tokens are missing.
- Autoregressive repetition can persist even when the cache retains both dataset labels.
- A larger output cap might only extend repetition. List-content loss and cap exhaustion are separate phenomena.
- The source supports UDD, and the reference is not an exhaustive factuality oracle.
- The unsuffixed name URPC2020 occurs legitimately in the source when it refers to the contest releases.

### Teammate checks

1. Check ZJ versus DL in the summary table and in the detailed dataset descriptions.
2. Count the repeated URPC2020 items. Inspect length_limit separately from factual correctness.
3. Do not label UDD or the year 2020 as fabricated.
4. Judge whether the answer must include five distinct URPC datasets. Judge whether adding source-supported UDD is acceptable.

**Proposed causal test (not performed):** First, test restoration of the distinguishing ZJ/DL token spans at unchanged HeadKV capacity against a matched irrelevant-span control. Separately, extend the generation cap and inspect whether repetition continues. Then test a list-format constraint in its own condition. These interventions answer different questions, so do not conflate them.

**Provenance:** input-map SHA-256 `8b68089c7831aca42118a62d6fdeb42a5f99f7bd6358e686a6807e827d66e048`. HeadKV (Factory HeadKV-R2) trace SHA-256 `37410984b7c4764e3f8ee6e7a15eac426461bca4a336ae0cf22f627d28679c59`. `case_metrics.json` stores per-token counts, all per-layer/head capacities, all occurrences, and allocation records under `headkv-078`.
