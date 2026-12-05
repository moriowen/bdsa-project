# Human review of Experiment A

**Current status: pending.** Successful execution, matching generated tokens and a passed collection audit validate the recorded experiment; they do not establish that an answer is correct. Use only the new run `expA_128_20261125_v1` for this review.

Start with [Design](DESIGN.md), [Results](RESULTS.md) and the [50 input comparison pages](cases/README.md). The [all-condition table](data/all_conditions.csv) contains the 250 conditions, and the [review worksheet](data/review_template.csv) is ready for annotation. [Frozen inputs](provenance/inputs.jsonl) contain the actual context, question/instruction, reference answers and input IDs. Full traces and character maps are supplied with the complete run archive described in [Reproduction](REPRODUCE.md).

## A common workflow for each input

1. Read the actual context and question/instruction delivered to the model. Write a short checklist of the required facts or behavior before comparing method names.
2. Read all five answers side by side, including FullKV. Use the same checklist for every answer. Hide method names where practical.
3. Record `no issue found`, `issue found` or `deferred`, with the reviewer, the specific requirement, the answer excerpt, and the source span that supports the decision. “No issue found” means no issue was found within the reviewed criteria, not a proof of complete correctness.
4. Check generated length and stopping reason. Distinguish an unsupported claim, an omission, a surface-form difference and an answer cut off at the output cap.
5. For an interesting difference, locate the relevant source characters in the input map and examine the same evidence span in every method's trace. Keep the definition of the span fixed across methods.
6. Have a second member independently check every example intended for the presentation. Preserve disagreement or uncertainty rather than forcing agreement.

Keep automatic score and human judgment in separate columns. FullKV and the benchmark reference answer can also be incomplete or problematic; neither automatically settles a source-based disagreement.

## Task-specific criteria

| Task | Check | Do not conclude |
|---|---|---|
| MultiFieldQA, HotpotQA, Qasper | Required facts and conditions; names, quantities, signs and relationships; unsupported additions. For Qasper, also check yes/no and unanswerable responses against the supplied text. | A low F1 necessarily means a factual error, or a high F1 means every required condition is present. |
| MultiNews | Major events/facts and their relationships; entity/number errors; source-unsupported claims; important omissions under the summary instruction. | Every omitted detail is a failure, or ROUGE-L alone verifies factual correctness. |
| LCC | Consistency with surrounding code, identifiers, syntax and intended operation; whether a different continuation can also be valid. | A string mismatch proves incorrect code, or functional correctness is established without execution tests. Record whether any tests were actually run. |

## Reading retention evidence

The model has **256 layer/KV-head pairs**: 32 layers × 8 KV heads. For a selected source span, report:

- **Retention fraction:** retained span-token/pair cells divided by all span-token/pair cells.
- **Whole span in N pairs:** how many pairs contain every token in that span.
- **Union coverage:** fraction of span tokens retained in at least one pair.

Use the frozen token-to-character maps, not a search for similar-looking generated text. Check whether the relevant words or facts occur more than once in the input and distinguish those occurrences. Maps identify original `context`/`input` fields; article boundaries inside a multi-document context may require manual inspection.

A trace describes stored KV positions after prefill and the later positions appended during decoding. It does not measure whether a stored fact was used. Complete union coverage does not mean every head has the whole evidence; partial retention does not establish that missing positions caused a wrong answer. This experiment did not restore evidence or run another causal intervention.

## Individual and shared deliverables

Each compressed-method owner reviews that method's 50 answers and reads the other methods for the same examples. Divide the 50 FullKV answers among the four reviewers, for example 13/13/12/12, so the baseline receives the same review standard.

Prepare **five comparison examples**, normally one per task, and **two deeper explanations**. At least one deep example should be shared by all four members so the team can explain every method on the same input. Prefer examples where another method meets a requirement and the assigned method does not, but do not manufacture five failures: include success, common failure or no-difference cases when those are what the new data show. Do not replace selected inputs or regenerate answers to obtain a more convenient case set.

For each example, provide a compact table:

| Section | Required content |
|---|---|
| Input | Task, frozen source ID, question/instruction, input length and relevant source excerpt with character offsets |
| Answers | All five outputs, automatic scores, output lengths/stopping reasons and source-based human judgments |
| Retention | The same evidence span's retention/whole-span/union measures across methods; relevant layer/head allocation observations |
| Observed facts | Statements directly supported by the saved answer, source or log |
| Possible explanation | One specific hypothesis, plus a plausible alternative explanation |
| Limitations | What the observations do not resolve; review disagreements; missing functional tests or causal evidence |

An appropriate observation is: “The answer omits condition X, and the marked source span has lower retention in this method.” The causal statement “discarding that span caused the omission” remains a hypothesis here. If evidence is retained but the answer is wrong, report that too; do not equate retention with successful use.

## Reporting the results

- Keep experiment settings, measured results and interpretation visibly separate.
- Use the task-specific metric; do not mix F1, ROUGE-L and code similarity into one accuracy.
- Report time with answer quality, output token count and stopping reason. Distinguish per-input repetition variability from differences among the ten questions.
- Compare each method with FullKV on the same inputs, and compare compressed methods directly when their reviewed answers differ.
- Treat short/long groups as different sets of examples. Content and difficulty can explain group differences; this is not a controlled length intervention.
- Describe findings as observations on these selected examples and this implementation. General superiority, causal mechanisms and world-first novelty require additional evidence.

For the paper comparison, each owner should identify an original-paper claim/figure, summarize its conditions, list how this experiment differs, and explain whether the new observations are consistent with that claim. Original papers also contain mechanism discussions and ablations; do not claim they report only averages or that this project is the first to analyze failure causes.
