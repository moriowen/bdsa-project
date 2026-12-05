# Team review of the new results

Start with the [twenty candidate cases](trace_failure_candidates/README.md): five for each compressed method, drawn from `main_16mib_trace_20261103`. Each case includes the original question, complete source context, exact outputs for all five methods, F1 and stopping reason, source retention, hypotheses, alternatives, and specific human checks.

Assign one method per reviewer. Independently judge FullKV and the compressed answer, accept or reject each candidate, quote decisive evidence, and keep causal hypotheses separate from observations. In particular, #34 has an incomplete FullKV baseline and #63 needs a regime/scope judgment. Fewer than five confirmed cases after review is an acceptable result.

Copy [the populated candidate queue](trace_failure_candidates/review_queue.json) to a reviewer-specific file and fill its empty human fields. The [general template](team_review_template.json) remains available for additional cases. Neither file contains completed human labels. Store annotations under `review/`, never inside the immutable run.

Read the [source-alignment correction](trace_failure_candidates/ALIGNMENT_CORRECTION.md) before interpreting tokens: the original maps contain many empty offsets, and all new analysis uses a byte-verified derived mapping. The provided validator and builder require no inference or model download. Original answers, raw retained indices, and archive hashes are unchanged.

See [failure-review rules](../docs/FAILURE_REVIEW.md), [diagnostic plan](../docs/DIAGNOSTIC_PLAN.md), and [complete result package](../main/results/main_16mib_trace_20261103/README.md). Earlier outputs and reviews remain withdrawn. Rebuild the package inventory when adding accepted annotations.
