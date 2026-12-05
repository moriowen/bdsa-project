# Retention traces and causal follow-up

The replacement experiment `main_16mib_trace_20261103` produced all 525 answer records with retained-position logging and passed calibration. Slurm completed successfully with exit code `0:0`. Both local experiment audits passed, and the full local trace report matches the ICE report for all 525 traces and 92 input maps. Use the [result package index](../main/results/main_16mib_trace_20261103/README.md) to locate the new evidence and read [Results](RESULTS.md) for the completed technical checks and interpretation limits. Human correctness and causal explanations remain unverified; this run includes no controlled causal intervention.

## Required observations

For each question and method, retain the exact input-token identity and source-text alignment, original prompt positions retained by every layer/native KV head, recent-window membership, capacities, selection scores, and allocation information. Ada records must expose the allocation intermediates needed to understand its input-dependent budgets. Keep generated tokens, stopping reasons, K/V bytes, and source/config/runtime hashes with the trace.

The selected positions exist inside the pinned implementation before K/V gathering. The implementation compresses prompt memory during prefill and appends generated-token K/V during decode. A prefill retention map plus the decode append-position mapping can identify the stored sequence without duplicating the prompt trace on every step. Full attention-matrix capture is not required and must not silently change the attention backend.

Validate each new trace against actual layer/head lengths, position bounds, and the frozen source-text mapping. The independent row comparison found all 525 new records identical to the locally retained earlier records in generated tokens, input identity, head lengths, K/V bytes, and termination. Earlier position sets were not recorded, so position-set equality cannot be assessed. Timing and peak GPU memory include instrumentation overhead and are not an uninstrumented performance benchmark.

## Choose cases after verification

Human reviewers first confirm the question, source evidence, FullKV correctness, compressed-answer error, reference quality, and stopping behavior. Include repeated occurrences of relevant evidence and competing facts. Do not choose cases solely from low F1 or assume that a removed source position erased every representation of the fact.

## Controlled causal tests

1. Reproduce the selected instrumented answer under a new diagnostic ID.
2. Restore source-evidence K/V positions while preserving capacity, layout, model inputs, and the method's computation path.
3. Compare with several same-sized replacements using unrelated positions.
4. Where useful, remove the target evidence from a correct-answer cache and test the reverse effect.
5. Inspect the earliest output divergence or correct/incorrect continuation probabilities under a common prefix when retrieval and later generation need to be separated.

Targeted restoration is an oracle-guided diagnostic, not ordinary benchmark performance. Rescue is evidence that access to those K/V contributes under the intervention; failure to rescue does not establish that evidence retention was irrelevant.

## Allocation hypotheses

| Hypothesis | Controlled comparison |
|---|---|
| Pyramid's depth-dependent allocation contributes to failure | Flatten or otherwise predeclare a new layer schedule at the same total bytes and computation path. |
| Ada's input-dependent allocation underfunds useful heads | Compare dynamic and uniform within-layer allocation in the same implementation path. |
| Head's fixed importance allocation does not suit the question | Compare the fixed table with a declared alternative at the same measured bytes and path. |
| Snap's selection fails to preserve complete evidence | Test a predeclared selection change while holding capacity and other computation fixed. |

These are separate follow-up conditions. Position selection and capacity allocation are distinct interventions. K/V values are contextual representations, so conclusions must account for information distributed over positions and layers. Logs make these questions observable; they do not establish a unique failure cause by themselves.
