# Experiment A: design and measurement protocol

**Run:** `expA_128_20261125_v1` · **ICE job:** `7325778` · **Execution date:** November 25, 2026 (America/New_York).

This experiment compares FullKV and four KV-compression implementations on the same 50 inputs. It records answer quality, generation time, input/output length, K/V storage and PyTorch GPU memory using common measurement definitions. All answers, timings and retention traces were generated for this run. Existing verified code, model weights, tokenizer, environment and the fixed HeadKV importance table were reused; previous experimental results were not imported.

See [Results](RESULTS.md) for observations, [Reproduction](REPRODUCE.md) for the artifacts and commands, and [Review guide](REVIEW_GUIDE.md) for the human work that remains.

## Questions and scope

1. For the same input and prefill KV budget, where do the methods produce different answers or quality scores?
2. How do measured generation time and memory differ, with output length and stopping reason visible?
3. What differences appear in the shorter and longer selected examples, and what can retained-position logs help explain?

This is an empirical comparison of the recorded implementations and selected examples. It is not an exact reproduction of the original papers or the complete official LongBench evaluation. It contains no evidence-restoration, allocation-ablation or other intervention experiment. Retention is an observation of stored information, not proof that the model used it or that eviction caused an error.

## Inputs and evaluation

LongBench v1 supplies five datasets. Each contributes five examples from the shorter half and five from the longer half of its eligible inputs.

| Dataset | Task | Automatic metric | Maximum generated tokens | Original / eligible / selected |
|---|---|---|---:|---:|
| `multifieldqa_en` | Multi-field document QA | QA F1 | 64 | 150 / 92 / 10 |
| `hotpotqa` | Multi-document QA | QA F1 | 32 | 200 / 29 / 10 |
| `qasper` | Research-paper QA | QA F1 | 128 | 200 / 186 / 10 |
| `multi_news` | Multi-document summarization | ROUGE-L | 512 | 200 / 186 / 10 |
| `lcc` | Code completion | Code edit similarity | 64 | 500 / 478 / 10 |

Scores use the pinned official metric functions, taking the maximum over the available reference answers, and are displayed on a 0–100 scale. The different task metrics are not averaged into one overall accuracy. FullKV is a comparison condition, not ground truth. Raw generated text and the text used for scoring are retained; LCC uses the official first-acceptable-code-line extraction.

The official task prompts are fixed at LongBench code commit `2e00731f8d0bff23dc4325161044d0ed8af94c1e`. QA and summarization use the pinned Llama-3 chat template with one user message, no extra system message and an assistant generation prefix. LCC has no chat wrapper and uses normal tokenization with special tokens enabled. The final token sequence, including special tokens, is the unit of input identity.

Selection is independent of generated answers:

1. Exclude inputs whose final input length plus the task's output cap exceeds 8,192 tokens. Do not truncate the original context.
2. Exclude inputs that cannot meet the common budget under the fixed allocation rules. Static capacity checks precede selection; actual logical and storage bytes are checked during execution.
3. Sort eligible inputs by `(final input length, source ID)` and split them into halves; the longer half receives the extra input when the eligible count is odd.
4. Within each half, select the first five by ascending `SHA256("resubmission_20261125/A/" + task + "/" + source_id)`.
5. Freeze IDs, complete text, references, token IDs, hashes and exclusion reasons before generation. Every method receives the same final token IDs for each selected input.

The input manifest retains all candidate decisions. Exclusion-reason counts may overlap. In particular, MultiNews has both length and capacity exclusions. This eligible subset differs from an evaluation that truncates overlong inputs, and HotpotQA's 10 examples come from only 29 eligible examples. No post-result replacement was performed.

“Short” and “long” are relative to each task's eligible distribution. They are different questions/documents, not two lengths of the same question. Their differences can reflect content and difficulty as well as length.

## Model, environment and budget

| Item | Setting |
|---|---|
| Model/tokenizer | Meta-Llama-3-8B-Instruct, revision `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2` |
| Precision/layout | BF16; 32 layers, 8 native KV heads per layer, head dimension 128; no quantization |
| Generation | Batch size 1, greedy decoding, fresh cache for every generation, seed 42 |
| Stopping | EOS/EOT IDs `128001` and `128009`, or the task-specific output cap; reason and generated token IDs saved |
| Hardware | One NVIDIA A100 80GB PCIe; the same GPU UUID and runtime were checked across workers |
| Software | Python 3.11.9, PyTorch 2.4.1+cu121, Transformers 4.44.2, FlashAttention 2.6.3; complete package and environment records saved |
| Common selection settings | Observation window 8, max pooling kernel 7, mean GQA score aggregation, no K/V merging |
| Compressed budget | 16,777,216 bytes ±0.5% immediately after prefill, enforced for both logical bytes and unique tensor-storage bytes |
| FullKV | Uncompressed and uncapped |

The common budget is approximately 128 retained positions per layer/KV-head pair on average:

`2 (K/V) × 32 layers × 8 KV heads × 128 positions × 128 dimensions × 2 bytes = 16 MiB`.

Equal byte budgets do not require identical nominal arguments. The frozen settings account for allocation, recent-window handling and rounding in these implementations.

| Implementation | Allocation distinction | Frozen method parameters |
|---|---|---|
| SnapKV | Uniform layer/head capacity | `max_capacity_prompt=128` |
| PyramidKV | Capacity varies by layer | `max_capacity_prompt=117`, `beta=20` |
| Factory Ada-SnapKV | Input-dependent head allocation within a layer | `max_capacity_prompt=128`, `floor_ratio=0.2`, `normalize=true` |
| Factory HeadKV-R2 | Fixed retrieval/reasoning head-importance allocation | `max_capacity_prompt=120`, `head_beta=1.01`, pinned importance-table hash |

The Factory base commit is `94255b6fe5127117f2e7f3b6d7ca7bd155ba9ab0`; the distributed source snapshot and manifest also preserve the actual local implementation. HeadKV query-head importance is reduced to native KV heads by this implementation. Timing differences therefore describe these software paths, not an implementation-independent algorithm ranking.

The 16 MiB budget covers K/V tensors after prefill, including retained recent positions. It excludes model weights, selection scores, indices and temporary tensors. The cache grows during generation. End-of-generation K/V size is recorded at the last executed forward; the last emitted token has not yet been forwarded into the cache.

## Execution and repetition

| Execution kind | Count | Purpose |
|---|---:|---|
| Reference | 250 | One new answer per input/method, cache measurements and trace-disabled GPU-memory measurements |
| Diagnostic trace | 250 | Actual retained positions, scores/allocation metadata and input-to-source alignment |
| Main timing | 1,250 | Five new complete generations per input/method |
| Excluded repetition probes | 75 | Three timings for each method on the longest selected input of each task: 25 conditions |
| Excluded warmups | 150 | Three complete generations before each of the 50 workers |

The prospective rule selected **R=5**: compute the sample coefficient of variation of each three-probe condition, then use five repetitions if their 90th percentile is at most 0.05; otherwise use ten. The observed percentile was **0.0028128781**, about **0.281%**. The decision was saved before main timing. This operational rule is not a precision guarantee or a professor-specified repetition count.

Each worker warms up on its selected shortest, middle and longest inputs. Main timing rotates method order across rounds; input order is deterministically hashed from run ID, execution kind, repetition and input ID, identically for all methods in that round. Actual order manifests are saved. Validation and the excluded probes were integrated into the main batch; no separate pilot job was run.

All 250 traces and all 1,250 main timed outputs matched their corresponding reference generated token IDs. Repeated generations are timing measurements of the same 50 inputs; they do not increase the number of independent quality questions.

## Measurement definitions

| Quantity | Recorded interval or scope |
|---|---|
| Primary generation latency | Host `perf_counter` from immediately before generation-start event recording to CUDA synchronization after generation finishes. Inputs are already on the GPU. |
| Prefill CUDA time | CUDA events immediately before and after the first model forward, including KV selection/compression and logits computation. It excludes first-token selection and is not end-to-end TTFT. |
| Whole-generation CUDA elapsed | Events around the complete generation call; an elapsed stream timeline, not a sum of active kernel times. |
| Post-prefill CUDA time | First-forward completion event to generation completion event; includes subsequent decoding, token selection and stopping overhead. |
| Post-prefill time per decode forward | Post-prefill elapsed time divided by the actual decode-forward count; undefined when the count is zero. It is not pure per-forward kernel time. |
| PyTorch GPU memory | Allocated/reserved bytes before generation, peak allocated/reserved bytes, and peak-allocated minus baseline-allocated. Peak statistics reset per reference generation, with retention tracing disabled. |
| K/V storage | Logical bytes, unique storage bytes, shape, dtype and per-layer/head lengths after prefill and after the final executed forward. |

Timing excludes model loading, tokenization, input transfer, output-text decoding, scoring, retention-log I/O and Slurm queue time. Method-specific compression stays inside the measured generation path. The unsynchronized host-prefill-dispatch field is only an enqueue/dispatch proxy. Wall time and CUDA time must not be subtracted to create a new timing component.

Memory measurements include model/input tensors and temporary allocations; they are not total device VRAM usage. The peak increment is not KV storage alone. Cache reset, garbage collection, allocator-cache cleanup and synchronization follow the same policy across methods. Memory is measured in the reference executions, separately from the repeated primary timing measurements.

Retention traces record actual selected/gathered positions and validate them against saved K/V layout. Input maps connect token positions to final-prompt characters and original `context`/`input` character spans, distinguishing source text, instructions and special tokens. These logical source-field IDs do not invent separate article boundaries inside a multi-document context.

## Aggregation and interpretation

Quality is summarized separately for each task's 10 inputs. For each input/method, retain all five times and their median, IQR, mean, standard deviation and range. The planned primary task latency is the **arithmetic mean of the 10 per-input medians**; show the individual inputs and output lengths as well. Paired FullKV differences or ratios use the same input on both sides. A median of paired speedup ratios, if shown, is a separately labeled descriptive statistic.

Only conditions with all planned repetitions valid and token-identical to the reference enter primary timing summaries. Missing records, OOM, runtime errors, budget failures and output mismatches remain distinct from model wrong answers; they are not assigned zero quality or zero time. Output-cap hits remain scored outputs, with truncation risk shown separately.

This run passed the automatic collection audit, but **human correctness review and causal explanations remain pending**. Ten examples per task do not establish a general ranking, statistical equivalence or monetary cost savings. Different output lengths can change total generation time; shorter answers alone do not prove faster processing.

## Relationship to the instructor's requests

| Requested work or design choice | How Experiment A addresses it |
|---|---|
| Five benchmarks, ten examples each, compared across methods | Five LongBench datasets × 10 common inputs × FullKV and four compressed methods. The task names and inclusion of FullKV are the team's concrete design. |
| Compare the same examples and explain what happened | All methods share frozen input IDs/hashes; complete answers, source mappings and retention logs are available. Human interpretation still needs to be completed. |
| Measure time/resources alongside answer quality on the same workloads | Task-specific quality, repeated synchronized generation time, output length, K/V size and PyTorch memory are reported together. No dollar-cost estimate is claimed. |
| Examine long and short inputs | Separate selected length halves are available. Experiment A does **not** perform same-question length manipulation, so it does not isolate a pure length effect. |
| Explain the original papers and what the team did differently | Each method owner must separately compare the relevant paper's claims/settings with this fixed-budget implementation and the new observations. Running this experiment alone does not establish novelty. |
| 128-position budget, chosen task caps and R=5 | These are team/benchmark-derived settings, not verbatim instructor requirements. A requirement to repeat latency exactly 20 times was not verified from the available recordings. |

The next step is source-based review of the new answers, followed by concrete observations that distinguish what was measured, what may explain it and what remains unresolved.
