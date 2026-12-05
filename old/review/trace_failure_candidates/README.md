# Twenty failure candidates from the position-trace run

**Run:** `main_16mib_trace_20261103`. **Status:** source-grounded AI review, awaiting human judgments. There are **five candidates per compressed method, covering eight distinct questions**. Repeated questions are deliberate comparisons across methods, not independent failures. These selected examples do not estimate error rates or rank the methods.

Every case includes exact outputs for all five methods, the source context and reference, official F1, stopping reason, quoted evidence, measured retention, an explanation to test, alternatives, and specific teammate checks. All data come from the new run. No answers were regenerated and no old case review was reused.

**Read the [source-alignment correction](ALIGNMENT_CORRECTION.md) before interpreting positions.** Original saved offsets are incomplete for many ordinary tokens. The analysis reconstructs complete alignment from saved token pieces, with byte-exact validation of all 92 prompts and an independent vocabulary/Unicode check. Raw run files and release archives remain unchanged.

## Cases to assign

The numbers below are the new run's `evaluation_order`. Each detailed case also records its full question ID.

| Method | Five candidates | Main comparison with FullKV | First human check |
|---|---|---|---|
| [SnapKV](snapkv.md) | #1, #30, #50, #56, #78 | Changed scaling exponents; omitted GPT-2 and duplicated XLM-RoBERTa; unsupported publication title; V+ replaced by a second V−; invented dataset years | Normalize notation without erasing sign/exponent differences; verify exact entity lists against the source |
| [PyramidKV](pyramidkv.md) | #1, #50, #63, #65, #78 | Changed scaling law; unsupported title; a conditional linear relation presented generally; missing downturn; repeated dataset list | Check physical regimes in #63 and the full rise–peak–decline relation in #65 |
| [AdaKV / Ada-SnapKV](adakv.md) | #1, #30, #50, #65, #78 | Changed exponents; GPT-2 replaced with unsupported GPT-3/4/5; unsupported title; missing downturn; unsupported dataset years | Separate source-backed names from plausible continuations, and check omitted qualifications |
| [HeadKV / HeadKV-R2](headkv.md) | #1, #34, #50, #65, #78 | Changed time exponent; corrupted derivative; altered publication title; missing downturn; repeated dataset years | Check algebra branch by branch; FullKV #34 is itself cut off, and HeadKV #78 reaches the output cap |

FullKV is a comparison condition, not ground truth. In **#34**, it preserves the correct nonzero derivative branch but reaches the 64-token cap before completing the zero branch. Treat this as a local algebra comparison, not a fully correct-versus-incorrect answer pair. In **#63**, the question/reference underspecify the physical regime; a human must decide whether an unqualified linear relation is unacceptable. Do not force either candidate into a confirmed-error label.

## What the retained positions support

| Storage rule observed in this run | Concrete evidence in these cases | Defensible interpretation |
|---|---|---|
| SnapKV: 128 input tokens at every layer/KV head | In #1 the six-token time exponent has 0.4% mean retention. In #56, however, V+ mentions have 27.1% retention and all their tokens coexist in 20 layer/head pairs despite the wrong sign | Sparse formula access is a testable explanation for #1. “The positive sign was entirely discarded” is contradicted by #56 |
| PyramidKV: uniform within each layer, tapering from 221 to 35 tokens/head | #65's decline clause has 1.1% retention in layers 24–31, versus 5.6% for the rising clause; the decline still appears in full in two earlier pairs | Reduced late-layer access is plausible, but the taper has not been shown to cause the omission |
| AdaKV: input-dependent head allocation within layers | Candidate capacities range from 35 to 354 tokens/head. In #65 the omitted decline clause retains 9.7% on average and is complete in nine pairs | Allocation differs as designed, but more retained evidence than SnapKV does not prevent the omission; a “starved important head” claim is unproven |
| HeadKV: fixed importance-derived head budgets, 10–736 tokens/head | #65's complete relationship survives in seven pairs and the decline clause in 22, yet the answer omits the decline | Fixed unequal budgets are visible in the logs. This is evidence against explaining every error as total evidence loss; it does not establish which heads were useful |

**A particularly useful shared case is #78.** Every literal `DL` suffix occurs at original input positions **537, 814, 1813, 1884**. None is retained by SnapKV, PyramidKV, or AdaKV in any of the 256 layer/head pairs. HeadKV retains position 537 in three pairs; its other three occurrences are absent. The answers lose the ZJ/DL distinction, but their decoding behaviors differ: SnapKV/AdaKV invent later years and stop at EOS; PyramidKV repeats a four-item sequence and stops at EOS after 60 tokens; HeadKV repeats `URPC2020` and reaches 64 tokens. These are separable observations, not one proven causal chain. `UDD` is explicitly present in the source and must not be marked as a FullKV hallucination merely because the reference omits it.

In #50, both valid title/journal spans still have 100% union coverage in the four compressed methods, while wrong titles are produced. This is another reason to distinguish retaining literal evidence from successfully using it. The provided logs cannot measure attention to the stored evidence or establish that a particular retained passage drove generation.

## Minimum teammate deliverable

1. Read the five cases for your assigned method and the linked **complete contexts**. For #1/#34/#56, compare mathematical expressions symbol by symbol; for #30/#50/#78, verify names and question constraints; for #63/#65, verify regime and qualification.
2. Independently label **both FullKV and the compressed answer** as correct, incorrect, incomplete, or unclear. Accept or reject each candidate and quote the decisive source passage. The AI candidate label is not a human judgment.
3. Review the retention table and all occurrences. Record a literal observation separately from the proposed explanation. A token may remain elsewhere, and other cached vectors can encode information from discarded positions.
4. Record at least one alternative explanation and one controlled test. Use a copy of [review_queue.json](review_queue.json); keep the original experiment immutable. If fewer than five cases survive review, report that count instead of inventing failures.

The most useful first review round is #78 (shared dataset distinctions), #65 (missing qualification), #1 (exact formula), and SnapKV #56 (wrong sign despite retained evidence). #34 and #63 need the explicit baseline/scope caveats above.

## How the measurements work

For a quoted source span, the builder finds **all case-sensitive literal occurrences**, maps every overlapping token using the derived source alignment, and takes their deduplicated union. Some quotes deliberately cover a full proposition; others isolate a name or exponent. It separately records each occurrence in [case_metrics.json](case_metrics.json). This does not discover every paraphrase automatically; the full-context review remains necessary.

- **Retention:** retained evidence-token occurrences divided by `number of mapped evidence tokens × 256`, with 32 layers and 8 native KV heads. It is a descriptive coverage fraction, not an attention weight, probability, or semantic-importance score. Different quote lengths are not interchangeable units of difficulty.
- **All tokens / 256 pairs:** the number of layer/head pairs retaining every token in the quoted span (or combined literal occurrences). Understanding does not require any one pair to contain the whole quote; this is a diagnostic, not an acceptance rule.
- **Union:** fraction of evidence tokens retained in at least one layer/head. 100% union does not mean all are co-located or used. 0% for a literal token does not prove that its information is absent from every K/V vector.
- **Layer bands:** 0–7, 8–15, 16–23, 24–31, each containing 64 layer/head pairs. Capacities include the protected 8-token recent window.
- **Selection scores:** evidence scores compared with the lowest selected historical score **within each head**. Equality is counted separately because top-k ties may be either selected or dropped. Scores are not compared as calibrated causal importance across heads or methods.
- Positions are zero-based in the **complete formatted model input**, including chat-template/question tokens. Source character intervals are zero-based, half-open Unicode codepoint offsets. UTF-8 fragments may legitimately overlap a source character.

FullKV retains every mapped evidence token in every pair (100%). Verbatim context files and fenced source/output quotations preserve original whitespace. All output comparisons use the main phase only. Prefill selection is reused during decoding and generated K/V is appended; this implementation does not evict generated tokens during decoding.

## Selection and exclusions

The 92 new main answer comparisons were scouted with F1 as a navigation aid, then checked against the supplied source. The final set favors explicit symbol/entity differences and omitted conditions, while retaining two clearly flagged interpretation cases. This is a purposive review set, not a blinded or random sample.

Several tempting low-F1 examples were excluded: #40's complex-plane description is supported by the complex-valued latent-space source; #64 mostly restates environmental factors; #70's brother relation appears to refer to William rather than the Ralph named in the question, making the reference/baseline suspect; #86's generic fair-layout purpose is also supported by the source. Slight punctuation/order differences in #30's PyramidKV/HeadKV answers are not model-list errors. Higher F1 does not rescue missing qualifications in #63 or #65.

## Files and reproduction

- [selected_cases.json](selected_cases.json): exact evidence quotations and provisional written assessments.
- [case_metrics.json](case_metrics.json): exact answers, source/trace hashes, all occurrence/token/layer/head metrics and allocation records (about 10 MB).
- [review_queue.json](review_queue.json): twenty entries with **empty human judgment fields**.
- [alignment_validation.json](alignment_validation.json) and [independent validation](alignment_independent_validation.json): complete 92-input reconstruction checks.
- [Builder](../build_trace_failure_review.py), [measurement helper](../trace_retention_metrics.py), and [independent validator](../validate_trace_alignment.py): standard-library-only analysis; no inference or model download.

The readable pages and contexts are in Git; teammates do not need the large trace archives to start human review. To recompute retention, restore the complete run using the [result package instructions](../../main/results/main_16mib_trace_20261103/README.md), then from the repository root:

```bash
python3 review/validate_trace_alignment.py \
  --workspace main/workspace \
  --output /tmp/bdsa-alignment-validation.json
python3 review/build_trace_failure_review.py \
  --run-dir /absolute/path/to/restored/workspace/runs/main_16mib_trace_20261103 \
  --dataset main/workspace/data/multifieldqa_en.jsonl \
  --output-dir /tmp/bdsa-failure-review
```

The independent alignment validation needs only the core checkout. The candidate builder needs the restored raw traces. It validates exact source quotations, input identities and trace hashes before producing metrics. Code/specification hashes are recorded in its output; no path-dependent timestamps are used. Do not run with Python optimization flags that disable assertions. The original audit flags do not replace this added alignment validation.

No causal intervention has been run. See the [diagnostic plan](../../docs/DIAGNOSTIC_PLAN.md) for fixed-budget evidence restoration, matched controls, and common-prefix comparisons.
