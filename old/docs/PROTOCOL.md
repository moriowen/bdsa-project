# Main experiment protocol

Experiment ID: **`main_16mib_trace_20261103`**. All 525 new answer records completed successfully and calibration passed. Slurm completed successfully with exit code `0:0`. Both local experiment audits passed, and the full local trace report matches the ICE report for all 525 traces and 92 input maps. Earlier output sets are withdrawn from this repository. Read [Results](RESULTS.md) for current availability and [Failure review](FAILURE_REVIEW.md) for the review procedure.

This is a comparison of **pinned KVCache-Factory implementations with native KV-head storage and a matched measured prefill K/V budget**. It is not a claim to reproduce every condition of the original method papers.

## Research question

How do FullKV, SnapKV, PyramidKV, Factory Ada-SnapKV, and Factory HeadKV-R2 differ in generated answers when the compressed methods store approximately 16 MiB of prompt K/V? Which original input positions and allocation decisions accompany answer differences, and which observations warrant controlled causal follow-up?

The main comparison holds the model, tokenized inputs, generation rules, hardware/runtime, and measured compressed prefill K/V budget fixed. The methods intentionally differ in cache selection/allocation. Their attention implementation paths are not all identical, so this is not an allocation-only causal intervention.

## Why compare these four methods?

The scientific rationale for this set is to compare different ways of distributing a limited KV budget, then examine the answer differences against the same FullKV reference. The four pinned implementations provide the following contrasts:

| Method | Role in the comparison | Question it makes possible to investigate |
|---|---|---|
| SnapKV | Attention-based token selection with uniform capacity across layers and heads | What answer information survives when each layer/head receives the same number of retained positions? |
| PyramidKV | Layer-dependent capacity, with more positions in earlier layers and fewer in later layers | How do answers change when the budget is distributed unevenly across model depth? |
| Factory Ada-SnapKV | Input-dependent capacity redistribution across heads within each layer | Does adapting head capacity to the current input preserve different information from uniform allocation? |
| Factory HeadKV-R2 | A fixed layer/head capacity table derived from retrieval and reasoning importance scores | How does a prior importance-based allocation compare with input-dependent head allocation? |

These contrasts are useful for the team's failure-case discussion: uniform allocation, allocation across depth, input-adaptive allocation across heads, and fixed importance-based allocation suggest different hypotheses to check against the source text. FullKV supplies the uncompressed reference and helps distinguish compression-associated answer changes from errors already present in the baseline.

Using one pinned Factory codebase also permits a shared model, frozen inputs, generation settings, native KV-head layout, and runtime. In the main experiment, calibration further matches the **measured prefill K/V bytes** across the four methods. This makes the comparison tractable and controls several confounders, although the different attention/kernel paths prevent attributing every difference solely to the allocation rule.

This is a focused comparison, not an exhaustive survey or a claim that these are the four best methods. Their roles above describe the selected Factory implementations, not exact reproductions of all original-paper conditions. Distinct allocation patterns motivate hypotheses; they do not establish a particular failure cause.

**Decision-history boundary:** the archived plans and configurations establish that the initial StreamingLLM/H2O/SnapKV/PyramidKV set changed to the final set before the completed GPU pilot. They do not contain a complete contemporaneous explanation for replacing StreamingLLM and H2O. The rationale in this section is a retrospective explanation of the comparison's scientific value. Do not report poor accuracy or an observed GPU out-of-memory failure as the reason for those replacements: the preserved execution history does not establish either.

## Fixed inputs and model

| Item | Adopted condition |
|---|---|
| Model | `meta-llama/Meta-Llama-3-8B-Instruct` |
| Model and tokenizer revision | `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2` |
| Model layout | 32 layers; 32 query heads; 8 native KV heads; head dimension 128 |
| Precision | BF16; no model or KV quantization |
| Dataset | LongBench v1 `multifieldqa_en`, dataset repository `zai-org/LongBench` |
| Dataset revision | `5e628be450b7e67fb7ae6e201bd6d8f7056f7672` |
| Dataset SHA-256 | `0aac182fd317dcf6d74f8e1e0f3e61029407435346c2e0b3ff9fb45ae49c5c3f` |
| Source questions | 150 |
| Eligible main questions | 92; 58 excluded by the frozen length rule |
| Length rule | Final tokenized input + 64 output tokens must be at most 8,192; no truncation |
| Frozen input range | 1,345–8,079 tokens |
| Ordering | Ascending final input length, then question ID |
| Prompt | Pinned official LongBench prompt in one user message; tokenizer chat template; generation prompt added |

The 92-question main set includes the ten calibration/pilot IDs. It is **not an independent holdout set**. Some questions share context texts, and the official English-named subset includes other-language content. Retain the frozen source and inputs unchanged and account for these properties in interpretation.

Exact main inputs and hashes: [main input payload](../main/workspace/preparation_main/main_inputs.jsonl), [preparation manifest](../main/workspace/preparation_main/main_preparation_manifest.json), [eligible IDs](../main/workspace/preparation/eligible_ids.json), and [excluded IDs](../main/workspace/preparation/excluded_ids.json).

## Generation and isolation

- Greedy decoding: `do_sample=false`, `num_beams=1`, one returned sequence.
- Maximum 64 new tokens; minimum one new token; EOS IDs `128001` and `128009`.
- Batch size one. A fresh cache and reset sequence state for every question.
- A separate process for each method, in order: FullKV, SnapKV, PyramidKV, Ada-SnapKV, HeadKV-R2.
- Decode only generated tokens, skip special tokens, and do not truncate to the first line.
- Record execution errors, empty outputs, output-token IDs, actual decode steps, and EOS versus length-limit termination separately from answer correctness.

## What 16 MiB means

The target is **16,777,216 bytes ±0.5% immediately after prefill**, counting both K and V tensors over all layers and all eight native KV heads, including the recent-token window. FullKV has no compression limit.

This excludes model weights, temporary attention tensors, allocator overhead, and auxiliary metadata. It is not a cap on total GPU memory. Nor is it a fixed final-generation cache cap: every subsequent decode forward appends one position to each layer/head, adding 0.125 MiB in this model.

During prefill, the pinned implementation performs attention using the original full K/V and writes the selected K/V to the cache. Later decode steps use that compressed prompt memory. The comparison therefore concerns compressed stored prompt K/V used during subsequent generation, not attention over a pre-compressed input during initial prefill.

## Adopted method settings

All compressed methods use native KV-head storage, mean aggregation across grouped query heads, observation window 8, max pooling with kernel 7, and no K/V merging.

| Method | `max_capacity_prompt` | Additional settings | Intended allocation behavior |
|---|---:|---|---|
| FullKV | Unlimited | No compression patch | Every input position in every KV head |
| SnapKV | 128 | — | 128 positions per head in every layer |
| PyramidKV | 117 | `beta=20` | Depth-dependent schedule, with greater capacity in earlier layers |
| Ada-SnapKV | 128 | `floor_ratio=0.2`, `normalize=true` | Input-dependent redistribution across heads within each layer |
| HeadKV-R2 | 120 | `head_beta=1.01`; fixed retrieval+reasoning importance table | Fixed layer/head capacity allocation; input-dependent selection within each head |

These scalar capacity settings are intentionally different because a common nominal value does not guarantee equal measured storage across the implementations. Each new run must verify measured bytes against the adopted target. The historical pilot procedure is documented independently in [pilot/README.md](../pilot/README.md); its outputs are withdrawn.

For HeadKV, the importance-table SHA-256 is `4d23c9fb9026d9f08bf9d3399cb25bcf55dac42510b2a472dbe2fa92168bc924`. Capacity is fixed across inputs, but the selected token positions within each head remain input-dependent.

## Runtime and source pins

| Component | Version or revision |
|---|---|
| GPU | NVIDIA A100 80GB PCIe, one GPU |
| Driver | 615.71.09 |
| Python | 3.11.9 |
| PyTorch | 2.4.1, cu121 build |
| Transformers | 4.44.2 |
| FlashAttention | 2.6.3 |
| Tokenizers | 0.19.1 |
| NumPy | 1.26.4 |
| KVCache-Factory | `94255b6fe5127117f2e7f3b6d7ca7bd155ba9ab0` |
| LongBench scoring code | `2e00731f8d0bff23dc4325161044d0ed8af94c1e` |

The required dependency/runtime record is [runtime_lock.json](../main/workspace/ice/runtime_lock.json). Method source hashes and effective settings are in the [main configuration](../main/workspace/ice/main_config.json). A replacement run must record its own source/config hashes, runtime, trace schema, and complete result manifest. Preparation or authorization fields are not evidence of completion.

## Required retained-position records

The replacement run must record original input positions per layer/native KV head, recent-window membership, source-text alignment, head capacities, selection scores, and Ada allocation intermediates. Preserve the original token identities, model inputs, generation behavior, and computation paths. FullKV retains the entire prompt; decode appends must map to generated-token positions. Instrumentation must validate trace coverage, lengths, bounds, and artifact integrity without requesting a different attention backend.

Any comparison to previous outputs is an internal verification step using local/ICE-only reference material. Previous answers must not populate the replacement answer files or be republished as replacement results.

## Execution stages and acceptance checks

1. Prepare and freeze the exact tokenized inputs and IDs.
2. Run the ten frozen calibration questions for all five methods under the adopted measured-budget settings: **50 answers**.
3. Repeat three representative calibration questions for all five methods: **15 additional answers**.
4. Require successful execution, consistent inputs, valid complete trace records, matching representative repeat outputs, and the 16 MiB tolerance for compressed methods.
5. Run all 92 eligible main questions for all five methods: **460 answers**.
6. Score with the pinned official LongBench `qa_f1_score`, taking the maximum over accepted references for each question, then averaging and multiplying by 100.
7. Retrieve the complete experiment folder and scheduler logs; verify artifact hashes, trace integrity, and result audits. Publish completion only after these checks succeed.

The main outputs are generated under the adopted main conditions. They are not assembled from the older nominal-capacity pilot. Checkpoint reuse is allowed only for verified successful records under identical provenance; prior attempts are preserved.

## ICE submission

Use a new run ID and the explicit scheduler feature constraint `A100-80GB&cuda13`; requesting `gpu:a100:1` alone does not specify the 80GB model. The `cuda13` feature name is a cluster scheduling label; the required toolkit/PyTorch build remains CUDA 12.1. Confirm actual GPU/driver/runtime identity inside the allocation.

The full calibration, repeats, and main evaluation are authorized as one batch. Follow the [reproduction guide](../main/REPRODUCE.md), check Slurm accounting together with the new run status, and never duplicate an active submission.

## Interpretation boundary

Execution completion, reproducibility checks, and artifact integrity do not establish human answer correctness. Official F1 is a lexical overlap metric, not a binary correctness label. Source-supported paraphrases can receive low F1; missing qualifiers or wrong signs can be hidden by the score.

No replacement case labels or causal claims have been established yet. Retained-position traces record storage decisions, but a dropped evidence position causing a wrong answer still requires controlled evidence beyond correlation. See [Failure review](FAILURE_REVIEW.md) and [Diagnostic plan](DIAGNOSTIC_PLAN.md).
