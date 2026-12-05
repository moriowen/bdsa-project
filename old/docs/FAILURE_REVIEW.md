# Failure-review procedure for the replacement experiment

**Experiment:** `main_16mib_trace_20261103`.

[Twenty new candidates](../review/trace_failure_candidates/README.md) are ready: five per method, covering eight distinct questions. They include source quotations, all-method outputs, actual retention metrics, hypotheses and precise reviewer checks. They are AI-selected candidates, not completed human judgments. Earlier case lists remain withdrawn.

The original execution and integrity audits passed, but this review discovered incomplete character offsets in the saved maps. Use the [verified derived alignment](../review/trace_failure_candidates/ALIGNMENT_CORRECTION.md); directly using the original zero-width spans undercounts evidence. Raw retained indices and answers remain unchanged.
## Human review

For each candidate, retain its exact question ID and evaluation order. Read the original source context, question, reference answers, FullKV output, and compressed-method output. Judge FullKV and the compressed output separately as correct, incorrect, incomplete, or unclear. Quote the source passage and state the precise missing, changed, invented, or repeated fact.

Do not equate official F1 with human correctness. Distinguish formula/formatting differences, omitted qualifications, unsupported entities, reference defects, output caps, and baseline errors. Compare all methods on the same question to separate shared failures from method-discordant differences.

## Trace evidence

Use the corrected, independently validated source-text mapping and the per-layer/head retained original positions to inspect all occurrences of relevant evidence, not only one answer string. Record which evidence positions remain and which do not, together with capacities and selection scores. For Ada, inspect input-dependent allocation information; for HeadKV, distinguish fixed capacity allocation from input-dependent token selection.

A dropped evidence position is an observation, not proof that its removal caused the answer. Information may be represented at other positions or layers. Keep the observed failure, storage evidence, proposed mechanism, alternative explanations, and proposed test in separate fields.

## Team deliverable

Bring up to five defensible examples for each compression method. If fewer than five are supported, report the smaller count; do not force an ambiguous case into an incorrect label. Use the [team review workflow](../review/README.md) and [empty template](../review/team_review_template.json). More specific causal claims require the [diagnostic plan](DIAGNOSTIC_PLAN.md).

Original completed-run files remain immutable. Store human annotations under `review/`, including the reviewer, date, experiment ID, evidence, and reasoning.
