# KV Cache Experiment Plan and Team Runbook

Date: October 26, 2026  
Protocol: `pilot-1`  
Basis: KV Cache Experiment Plan V2, with verified source revisions and frozen pilot inputs.

## 1 Research question and scope

**When the same model receives the same question and context, how does the KV retention method affect its answer, and why does one method succeed when another fails?**

Each of four members owns one KV method. Everyone uses the same model, dataset, exact input tokens, generation settings, and evaluation rules. A shared Full KV run provides the uncompressed reference. The main contribution is an explanation of contrasting successes and failures, supported by controlled follow-up experiments. Running code and reporting average scores alone is insufficient.

This study compares **KVCache-Factory implementations in `kv_head` mode**. It is not a faithful reproduction of all four original papers. vLLM integration, training, cross-user cache reuse, and an adaptive method selector are outside the required experiment. A selector or fusion method is an optional extension after the failure analysis.

### What is fixed and what remains open

| Status | Items |
| --- | --- |
| Fixed for the initial pilot | Model and source revisions; four methods and Full KV; exact ten question IDs and input tokens; nominal capacity 128; method parameters; scoring and reporting rules. |
| Verified during preparation | The dataset has 150 distinct questions; 92 satisfy the final input length limit and 58 are excluded; the ten pilot inputs contain 1,345 to 8,079 tokens. These are preprocessing results, not model accuracy results. |
| Selected but not validated by a full CUDA pilot | Python and GPU package versions, BF16, SDPA, successful execution of all five modes, required GPU memory, and repeatability. |
| Determined after pilot measurements | The main evaluation's common actual KV budget and method-specific settings, acceptable residual storage difference, and any environment correction. |
| Organizationally unconfirmed | Named member assignments and team agreement. Member A–D below are responsibility slots, not claims that named people have accepted them. |

The instructions below are operational for the **ten-question pilot**, using the accompanying project files. The 92-question main evaluation has a fixed target set, but requires the pilot acceptance gate and a main-set runner extension described in Section 9. The current pilot runner intentionally accepts exactly ten inputs.

## 2 Resources and immutable versions

| Resource | Link and selected version |
| --- | --- |
| Model | [Meta Llama 3 8B Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct). Use this exact model, not Llama 3.1 or another size. |
| Model and tokenizer revision | [`8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct/tree/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2). Both use the same revision. |
| KV implementation | [KVCache-Factory at the selected commit](https://github.com/Zefan-Cai/KVCache-Factory/tree/94255b6fe5127117f2e7f3b6d7ca7bd155ba9ab0), full commit `94255b6fe5127117f2e7f3b6d7ca7bd155ba9ab0`. The short ID mentioned in V2 has now been resolved and verified. |
| Benchmark | [LongBench v1 documentation](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/README.md). Use `multifieldqa_en` only. |
| Dataset | [Official LongBench dataset](https://huggingface.co/datasets/zai-org/LongBench), revision `5e628be450b7e67fb7ae6e201bd6d8f7056f7672`. The original `THUDM/LongBench` location redirects here. |
| Pinned dataset download | [Official data archive](https://huggingface.co/datasets/zai-org/LongBench/resolve/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data.zip); use its `data/multifieldqa_en.jsonl` member. |
| Prompt and output length | [Official prompt](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/config/dataset2prompt.json) and [64-token output setting](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/config/dataset2maxlen.json). |
| Scoring | [Official metric functions](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/metrics.py) and [official aggregation](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/eval.py). |

The extracted dataset SHA256 is:

```text
0aac182fd317dcf6d74f8e1e0f3e61029407435346c2e0b3ff9fb45ae49c5c3f
```

The dataset contains `context`, `input`, `_id`, and `answers`. The `answers` field supplies reference answers for scoring; it is never added to the model input. Do not use the supplied `length` field to select questions. Selection uses the actual token count after the official prompt and model chat template have been applied.

## 3 Member responsibilities and method settings

All four members run **the same ten pilot questions**. The questions are not divided among members. Each member later evaluates their method on all 92 eligible questions under the agreed main protocol, and analyzes up to five qualifying failures of that method.

| Role | Assigned Factory method | Pilot parameters | Responsibility |
| --- | --- | --- | --- |
| Member A | `streamingllm` | `max_capacity_prompt=128`, `window_size=124` | Study first/last-position retention. Also coordinate the shared Full KV baseline and collect the common run files. |
| Member B | `h2o` | `max_capacity_prompt=128`, `window_size=8` | Study accumulated-attention selection and check long-input memory behavior. |
| Member C | `snapkv` | `max_capacity_prompt=128`, `window_size=8`, `kernel_size=7`, `pooling="maxpool"` | Study selection based on the final observation window. |
| Member D | `pyramidkv` | Same 128/8/7/maxpool settings, `beta=20` | Study retention allocated differently across the model's 32 layers. |
| Shared reference | `FullKV` | No compression patch; no capacity limit | Run once per common protocol and share with all members. |

For all compressed methods, set `kv_cache_granularity="kv_head"`, `gqa_score_agg="mean"`, and `merge=None`. Store native KV heads, as Full KV does. The pinned model has 32 attention heads and 8 KV heads. This setting differs from Factory's default `query_head` mode and can change selected positions; state the selected mode in every report. [Factory head-layout implementation](https://github.com/Zefan-Cai/KVCache-Factory/blob/94255b6fe5127117f2e7f3b6d7ca7bd155ba9ab0/pyramidkv/pyramidkv_utils.py#L133)

The shared runner also supplies kernel 7 and maxpool to StreamingLLM and H2O for consistent configuration. Their selected code paths do not use those pooling settings. Keep them unchanged rather than treating them as tunable parameters.

### What these Factory methods actually do

In the selected code, the four methods save compressed KV during prefill, while that prefill attention calculation still uses the full input KV. During generation, new KV entries are appended. These are not implementations of continuous fixed-size eviction throughout the whole generation. [Selected Llama attention code](https://github.com/Zefan-Cai/KVCache-Factory/blob/94255b6fe5127117f2e7f3b6d7ca7bd155ba9ab0/pyramidkv/llama_model.py)

- StreamingLLM saves the first 4 and last 124 input positions. Positions include chat-template tokens.
- H2O saves 120 positions selected by accumulated prefill attention plus the final 8 positions. Its scoring explicitly builds a full attention matrix, even when the attention backend is SDPA.
- SnapKV uses the final 8 input positions as its observation window, applies max pooling with kernel 7, and saves selected earlier positions plus that final window.
- PyramidKV uses related observation-window scoring, but changes the retention budget across layers.

These statements describe the pinned source, not an explanation already demonstrated for any failed question. Check retained positions before attributing a particular error to lost evidence.

## 4 Exact question set and input construction

The length rule is **final formatted input tokens + 64 <= 8,192**. Therefore, the input limit is 8,128 tokens. Exclude overlong questions identically for every method; do not shorten, summarize, or truncate their context.

Preparation produced 92 eligible questions from 150. Sort eligible questions by `(final_input_token_count, _id)` and select ten evenly spaced ranks, including both endpoints. The zero-based ranks are `0, 10, 20, 30, 40, 51, 61, 71, 81, 91`. This selection was based on input length and ID, without using reference answers or model outputs. It deliberately exercises short, medium, and near-limit inputs; it is not a random accuracy estimate.

| Pilot order | Exact question ID | Final input tokens |
| --- | --- | ---: |
| 1 | `22034e095a602824678c4028e6f605919ce520270dc06089` | 1,345 |
| 2 | `0ecdb8439f1360140995c6f5f6cc99c38cebb9216d1395e4` | 2,118 |
| 3 | `2d48bbc2bd6052c5e67824752a9296cbbc26351616cd6d7e` | 2,815 |
| 4 | `c6d0de0391867185e00e945075301d33fc1c5c05d2a7d082` | 3,186 |
| 5 | `b619fa683cbbeb8db3d575fc2e261940701a530452b14eef` | 4,166 |
| 6 | `191c14b84f0c8cdad3297f2bee552fb089178995208d7185` | 5,003 |
| 7 | `4ad542cf320f1c01a4bce92a59628789784cf9722d7d476c` | 6,212 |
| 8 | `5914446861ce8a3d0d9204dfc9d41edd747de735c3c3fc36` | 6,968 |
| 9 | `8fbf0a6531d9250e6bcda0c7ba456441f6d4073bf08de826` | 7,489 |
| 10 | `ddfed65e5495d0257b22a9537993c3453d8590cc94b8e0d6` | 8,079 |

Use the saved integer token lists in `preparation/pilot_inputs.jsonl` for execution. Do not reconstruct inputs separately in each member's runner. Every method must receive an identical token list and attention mask for a given ID.

The underlying prompt is:

```text
Read the following text and answer briefly.

{context}

Now, answer the following question based on the above text, only give me the answer and do not output any other words.

Question: {input}
Answer:
```

It is wrapped as one user message, with no system message, using the pinned tokenizer's `apply_chat_template(..., tokenize=True, add_generation_prompt=True)`. No additional BOS token is added. The token-list hash is SHA256 of its compact JSON representation encoded as UTF-8, with no final newline.

The main set is all 92 IDs in `preparation/eligible_ids.json`, also reproduced in Appendix A. The 58 excluded IDs and all 150 input lengths are recorded in `preparation/excluded_ids.json` and `preparation/input_manifest.jsonl`. Do not choose a different main subset after seeing results.

## 5 Common execution conditions

| Setting | Fixed initial value | Reason |
| --- | --- | --- |
| Model and KV precision | BF16; no weight or KV quantization | Avoid precision differences as an extra experimental variable. |
| Attention | SDPA, `output_attentions=False` | A common implementation path exists for all selected modes; compatibility still needs the pilot. |
| Generation | `do_sample=False`, `num_beams=1`, one returned sequence | Avoid sampling as a source of answer variation. |
| Output limit | `max_new_tokens=64`, `min_new_tokens=1` | Preserve the benchmark limit and Factory's minimum-length behavior. |
| Stop tokens | `[128001, 128009]`; pad token `128009` | Use the pinned model's end-of-text and end-of-turn tokens consistently. |
| Other generation settings | Temperature 1, top-p 1, repetition penalty 1, no-repeat-ngram size 0 | Neutral settings; sampling remains disabled. |
| Batch size | 1 | Preserve the supported single-question execution path. |
| State | `model.eval()`, inference mode, fresh cache and reset sequence state for each question | Prevent training behavior and cross-question cache contamination. |
| Isolation | Separate process per method; one GPU for each process | Prevent one method's monkeypatch from affecting another. |
| Seed | 42 | Record a common seed; verify repeatability instead of assuming it. |
| Decoding | Generated tokens only; skip special tokens; no whitespace cleanup or first-line truncation | Preserve the raw generated answer for common scoring. |
| Extra mechanisms | No merging, CPU/disk offload, or multi-GPU sharding | Keep the initial comparison focused on KV retention. |

Use the same GPU type and software environment for the common comparison. On a shared GPU, run jobs sequentially. Latency is secondary; do not compare timings from different GPU types or treat timings with measurement hooks as optimized serving performance.

### Initial environment

Use Linux x86_64 and one NVIDIA GPU supporting BF16 and the selected PyTorch/CUDA build. The GPU model, available VRAM, and driver must be recorded before running. No particular VRAM size or completion time has been validated. H2O's long-input attention-score allocation may be the limiting case.

| Component | Initial target |
| --- | --- |
| Python | `3.11.15` |
| PyTorch | `2.4.1`, CUDA `12.1` wheel |
| Transformers | `4.44.2` |
| Tokenizers | `0.19.1` |
| Hugging Face Hub | `0.24.7` |
| NumPy | `1.26.4` |
| Jinja2 | `3.1.6` |
| Accelerate | `0.34.2` |
| FlashAttention package | Not required for this SDPA setup |

Transformers matches the [pinned Factory requirements](https://github.com/Zefan-Cai/KVCache-Factory/blob/94255b6fe5127117f2e7f3b6d7ca7bd155ba9ab0/requirements.txt). PyTorch publishes the selected [2.4.1 CUDA 12.1 build](https://pytorch.org/get-started/previous-versions/#v241). This is a selected starting environment, not a claim that our complete pilot has passed on it.

The experiment runs the model directly through PyTorch and Transformers. It does not require an OpenAI or other hosted text-generation API. Hugging Face authentication is used to obtain the gated model files. The ordinary hosted answer-generation interface does not provide the internal KV control required here.

## 6 Setup and pilot commands

### Obtain the prepared project

Use the accompanying `KVCache_Pilot` project copy. The original local location is `/Users/tokyo/gt/BDSA/KVCache_Pilot`. On a GPU server, place your copy in a directory you can write to, and run the following commands **from inside that copied directory**.

The required contents are:

```text
pilot_config.json
run_pilot.py                 launch_pilot.py
score_pilot.py               prepare_weights.py
requirements-prepare.lock.txt
factory_audit.json
preparation/                model_metadata/
data/multifieldqa_en.jsonl
vendor/KVCache-Factory/      vendor/LongBench/
```

The companion `KV_Cache_Pilot_Handoff_EN.zip` supplies the team scripts, frozen inputs, source dataset, tokenizer metadata, and LongBench scoring source. It excludes model weights, credentials, virtual environments, and the large Factory repository. Extract it and enter its `KVCache_Pilot` directory. The team runner files are custom files accompanying this plan; cloning upstream Factory alone does not provide them.

If `vendor/KVCache-Factory` is absent, obtain the exact source snapshot with Git:

```bash
git init vendor/KVCache-Factory
git -C vendor/KVCache-Factory remote add origin https://github.com/Zefan-Cai/KVCache-Factory.git
git -C vendor/KVCache-Factory fetch --depth=1 origin 94255b6fe5127117f2e7f3b6d7ca7bd155ba9ab0
git -C vendor/KVCache-Factory checkout --detach FETCH_HEAD
git -C vendor/KVCache-Factory rev-parse HEAD
```

The final command must print the full commit shown above. If a prepared Factory checkout already exists, retain it and verify its commit instead of repeating repository setup. Preserve Factory's `.git` directory because the runner checks it. Preserve the relative folder layout and all frozen preparation files. Do not copy a Mac virtual environment to Linux.

Do not run the unmodified upstream `run_longbench.py`: it truncates long Llama 3 prompts and overrides its input-file argument. Our wrapper consumes the frozen tokens and does not truncate. [Upstream runner](https://github.com/Zefan-Cai/KVCache-Factory/blob/94255b6fe5127117f2e7f3b6d7ca7bd155ba9ab0/run_longbench.py)

### Create the GPU environment

These commands assume [uv is installed](https://docs.astral.sh/uv/getting-started/installation/). They install dependencies; they do not generate model answers.

```bash
uv venv --python 3.11.15 .venv-gpu
uv pip install --python .venv-gpu/bin/python torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python .venv-gpu/bin/python -r requirements-prepare.lock.txt accelerate==0.34.2
source .venv-gpu/bin/activate
uv pip freeze --python .venv-gpu/bin/python > environment_gpu.lock.txt
nvidia-smi
```

Save the complete dependency lock and GPU/driver information with the results. If installation fails, record the error and revise the common environment before running; do not let each member silently choose different versions.

### Obtain and verify the model

Each account downloading the model must have access to the exact [Meta Llama 3 8B Instruct repository](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct). Logging into Hugging Face alone does not imply model approval. With the pinned Hub version, use:

```bash
huggingface-cli login
python prepare_weights.py --download --model-dir models/llama3-8b-instruct
```

The downloader pins the selected revision, downloads the safetensors files, and checks their sizes and SHA256 values. It does not run inference. If a complete verified snapshot already exists on the GPU host, use that path and the corresponding manifest instead of downloading again.

Do not regenerate `model_metadata/access_status.json` or other frozen preparation files during ordinary setup: their hashes are part of input provenance. The weights downloader validates against the existing prepared metadata.

### Validate files without inference

```bash
python run_pilot.py --method FullKV --validate-only
python run_pilot.py --method FullKV --model-path models/llama3-8b-instruct --validate-only
```

The second command also checks the downloaded weight files. Successful `--validate-only` output means the files passed checks; it does not establish GPU compatibility or model accuracy.

### Run the shared baseline and each assigned method

**The following commands perform real inference.** Schedule them after GPU setup. Use `pilot_config.json`, not the separate CPU smoke configuration.

Choose one fresh run directory for the team's comparison. In the same activated shell, set:

```bash
MODEL_DIR="$PWD/models/llama3-8b-instruct"
RUN_DIR="$PWD/runs/pilot_gpu_001"
METHOD=FullKV
```

Member A first runs the following block with `METHOD=FullKV`. Each member then uses the same block with their exact method string: A `streamingllm`, B `h2o`, C `snapkv`, D `pyramidkv`.

```bash
python run_pilot.py --config pilot_config.json --method "$METHOD" --model-path "$MODEL_DIR" --output-dir "$RUN_DIR"
python run_pilot.py --config pilot_config.json --method "$METHOD" --model-path "$MODEL_DIR" --output-dir "$RUN_DIR" --repeat 1,5,10
```

Run the repeat command only after the initial ten-question run succeeds. It reruns the shortest, fifth, and longest pilot questions in a fresh process. The complete pilot contains 50 initial answers and 15 repeat answers. Only the 50 initial answers contribute to the five ten-question averages.

On separate machines, use the identical prepared project and protocol. Collect each method's `.jsonl`, `.meta.json`, `.protocol.json`, and corresponding `.repeat` files into one aggregation directory. Preserve their filenames and contents. The runner refuses to overwrite existing method results; use a new directory for a genuinely new run.

If one person operates the entire pilot sequentially, this alternative runs all five methods, repeats successful methods, and scores the results automatically:

```bash
python launch_pilot.py --config pilot_config.json --model-path "$MODEL_DIR" --output-dir "$PWD/runs/pilot_gpu_002"
```

Use a directory that does not already exist. Choose either the individual-member commands or this combined launcher for a run; do not execute both into the same directory.

### Score the individual-member runs

After collecting all five methods and their repeats:

```bash
python score_pilot.py --results-dir "$RUN_DIR"
```

Read `scoring/summary.txt` and `scoring/comparison.json`. The scorer performs no model inference. It retains per-question scores and compares generated token IDs on repeat runs. Exit code 2 indicates an incomplete comparison; code 3 indicates a repeat mismatch after otherwise complete scoring. Investigate the recorded details. A numeric score does not replace human correctness review.

The combined launcher already invokes scoring. If reviewing an updated collection, use a new scoring output directory with `--output-dir`; do not overwrite an earlier report.

## 7 What to measure and how to judge answers

### Answer quality

For each question, compute the official LongBench QA F1 against every accepted reference answer and retain the maximum. Report the mean of the ten per-question scores multiplied by 100, rounded to two decimals. The scorer uses the unchanged, hash-verified official normalization and F1 functions. Keep the raw answer alongside its score.

Use this human rubric for case analysis:

| Label | Rule |
| --- | --- |
| Correct | The answer addresses the question, agrees with a reference answer or a valid equivalent, and is supported by the supplied context. |
| Incorrect | The answer is wrong, materially incomplete, unsupported, or does not answer the question. |
| Unclear | A reference, interpretation, or formatting issue prevents a reliable decision. Record the reason and leave it for review. |

Do not turn F1 into correctness using an arbitrary threshold. A wording difference can lower F1 without making an answer wrong. Keep unclear cases out of binary success/failure claims while retaining their numeric F1. An execution failure or missing output is a separate status, not a normal wrong answer with F1 zero. Do not publish an apparently complete mean from only the successful subset.

The method owner makes the first human assessment. A second member checks each case used in the final comparison, including the Full KV answer. Unresolved disagreements remain `unclear`; they are not forced into the five failure cases.

### KV storage and execution

Record at **the end of prefill** and **after the final executed decode forward pass**:

- Every layer's K and V shapes, dtype, stored head count, and retained sequence slots.
- Logical KV bytes, calculated as tensor elements multiplied by bytes per element.
- Unique tensor-storage bytes, avoiding double-counting shared storage.
- Generated token IDs/count, actual decode forward count, and termination reason.
- Peak allocated and reserved GPU memory separately from retained KV bytes.

The final emitted token may not have been fed back through the model. Therefore, use actual decode forward counts when explaining cache growth; do not automatically add 64 cache positions.

At the initial settings and these input lengths, source arithmetic predicts:

| Method | Prefill positions per stored head | Logical prefill KV across all layers |
| --- | --- | --- |
| Full KV | Full input length in every layer | Depends on question length; unrestricted reference. |
| StreamingLLM, H2O, SnapKV | 128 in each of 32 layers | 16 MiB each. |
| PyramidKV | `242 - 7 * layer_index`, with layer indices 0–31 | 16.6875 MiB; 4,272 positions summed over layers, averaging 133.5 per layer. |

**These are calculations from the source and model dimensions, not measured results.** They include both K and V, 8 stored heads, head dimension 128, and BF16. The pilot must confirm actual shapes and storage. A common nominal value of 128 does not establish equal memory. [Retention and capacity code](https://github.com/Zefan-Cai/KVCache-Factory/blob/94255b6fe5127117f2e7f3b6d7ca7bd155ba9ab0/pyramidkv/pyramidkv_utils.py)

## 8 Pilot completion and error handling

The pilot passes when all of the following hold:

1. All five modes finish the same ten questions without unresolved execution errors or out-of-memory failures.
2. Model, token inputs, precision, generation settings, and stopping behavior match the frozen protocol.
3. Predictions, official F1, provenance, and KV measurements are complete and internally consistent.
4. All compressed modes demonstrably reduce retained KV relative to Full KV as expected.
5. The 15 repeat checks have no unexplained generated-token mismatch.
6. Human review finds Full KV successes that can support the later failure analysis.
7. The team records an actual-storage comparison protocol for the main evaluation.

If H2O or another method runs out of memory, preserve the selected ID and error. Do not replace it with an easier question, truncate only that method's input, or change only that method to another precision. First investigate a common hardware/environment solution. If scientific comparison conditions must change, create a new protocol version and rerun all five methods on the same ten pilot IDs.

Five failures per method are not required in the pilot. If every pilot answer is correct, continue to the fixed main set once the gate passes. Do not search for harder pilot IDs after seeing outputs.

## 9 Main evaluation and individual failure analysis

### Freeze the main comparison after the pilot

Use all **92 eligible questions**, including the pilot questions. With one shared Full KV baseline and four methods, this produces 460 main-evaluation answers. Treat this as an exploratory comparison: pilot outcomes help choose the main conditions, and the pilot questions remain in the main set.

Before main inference, the coordinator records a new main protocol containing:

- The tested environment and complete dependency lock.
- A common actual retained KV target **at prefill completion** for the four compressed methods.
- Each method's capacity/window settings and the measured residual storage mismatch, if any.
- The immutable 92 IDs, final input hashes, runner version, and metric version.

Match logical prefill KV bytes and verify allocated storage; do not equate the budget with total GPU memory. Compare end-of-generation KV separately because answer lengths can differ. Full KV remains unrestricted.

**Implementation prerequisite:** the supplied `run_pilot.py` and `score_pilot.py` validate ten inputs and do not support the 92-question main run. Before launching the main set, extend the shared runner/scorer together, save the exact token lists for all 92 IDs, and verify their hashes against the existing all-question input manifest. Preserve the same scoring, cache measurement, process isolation, and provenance rules. Verify the extension against the ten-question runner under identical settings. Do not bypass the ten-question guard by changing a count or inventing an unsupported CLI option.

This prerequisite and the measured capacity decision are the remaining engineering steps for the main evaluation; the pilot commands above are the executable starting point.

### Select five failure cases per member

After the complete main evaluation, each member identifies five distinct questions where their own method is human-incorrect. Prioritize questions where Full KV is correct, especially when another compressed method is also correct. For every chosen question, compare all five outputs already produced on the common set.

Keep three categories distinct: Full KV errors, formatting/scoring artifacts, and compression-associated failures. An output difference alone does not establish the cause. Report shared failures and cases where a compressed method succeeds despite a Full KV error, but do not present those as evidence that compression caused a loss from a correct baseline.

Record the number of qualifying failures found over all 92 questions and explain why the five presented cases were selected. Different members may select the same ID: twenty selected cases do not necessarily mean twenty distinct questions. If fewer than five qualify, report the actual count and leave additional conditions for a documented common decision.

### Individual investigation plans

The following are starting hypotheses to test, not findings to assume.

| Member | Initial question | First controlled follow-up |
| --- | --- | --- |
| A, StreamingLLM | Did the retained first/last positions omit the supporting evidence? | Locate evidence in the final token sequence. Move one necessary evidence span near the end without duplicating it, keep the question and meaning unchanged, recheck the length limit, and compare with the original input. |
| B, H2O | Did attention-based ranking retain distractors while discarding evidence? | Inspect retained evidence positions. Increase only the capacity in a separately labeled follow-up, keeping the final input identical, and test whether evidence retention and correctness change together. |
| C, SnapKV | Was the final observation window insufficient for selecting the needed evidence? | Compare window sizes 8 and 16 at nominal capacity 128, retaining the same input and other parameters. Record that this changes both the observation window and the recent/past allocation. |
| D, PyramidKV | Did the layer allocation remove evidence in layers where it mattered? | Inspect retained positions by layer, then increase only the nominal capacity in a separate run. Compare with SnapKV at a matched measured budget before attributing differences specifically to layer allocation. |

Choose follow-up capacity values after the pilot establishes a feasible range; 256 is a candidate, not a prevalidated requirement. Re-measure storage for every changed condition. Moving evidence may affect tokenization and the model itself, so rerun Full KV on the modified input and confirm the answer is still supported. Verify retained-position instrumentation on the ten-question pilot before relying on it; the current runner records shapes and bytes, not selected source-token positions.

For each proposed pattern, test at least two additional suitable questions or controlled variants. Record supporting results and counterexamples. If suitable examples are unavailable, state that the hypothesis remains weakly supported. Use all five methods when claiming that the change explains a cross-method difference; narrower checks can begin with the assigned method and Full KV.

## 10 Deliverables

Each member submits:

1. Their method's initial and repeat pilot files, then its complete main results after the main gate passes.
2. A concise explanation of the exact Factory behavior used and relevant differences from the original method.
3. A five-case analysis table, or an explicit explanation of a smaller qualifying count.
4. At least one testable failure hypothesis, controlled follow-up results, and limitations.

Use this case table structure:

| Field | Required content |
| --- | --- |
| Identity | Dataset ID; source run/protocol; method owner. |
| Evidence | Question, accepted answer, supporting context span, and its input-token positions. |
| Common comparison | Raw answers, F1, and human correctness for Full KV and all four methods. |
| Hypothesis | Specific proposed mechanism and the observation that motivates it. |
| Intervention | Exactly what changed; input hash and actual KV storage under the new condition. |
| Outcome | Results on the original case and additional cases; contradictions or alternative explanations. |

The team produces a common F1 summary with sample counts, measured KV storage, a comparison of the selected cases, and the final presentation/report/demo. Preserve raw outputs and protocol snapshots alongside the summary. The analysis itself is a valid project outcome; a new fusion method is optional.

## Appendix A Main evaluation question IDs

The following list is generated from the frozen `preparation/eligible_ids.json`, in ascending input-length order. It contains 92 distinct IDs. This set remains fixed even if a particular question is difficult or causes an execution error.

```text
22034e095a602824678c4028e6f605919ce520270dc06089
322b4b2b074049aac101086797d655a21671ef5a9f366353
d5422b0fdbed42c0f1d2213edb6c7637802452e4ca7287eb
c29e95ab6195406aceecf3874186150cb1b8b26db5bcd0e4
8e79ff617e6cfd373020194ce4cb84531a6aec6ab7e6cfc2
c4f2dfb06f56a185067d2f147c4d846aa0b895f1968eda12
3074f07df75f95b421d8871cb9f6448e130ad7d948b137b8
ed61bdde19a3446389e989c06ab4209f464f9484d42dbd1c
69e69439e349a539ca4cff96ae35aa8499ca61886801d488
25ebcea4435f88495b4175446d1d7d6dacb1034a8f861ca5
0ecdb8439f1360140995c6f5f6cc99c38cebb9216d1395e4
f01044ae4abc16064872421a7dc9b21c98dc2bb4f4b5351a
fc1544761460f97af3a338bbf3e3c648c00ec27b8b297069
934162f30867844eb8d74c9d62c1e2aba3fca790b5b1d53e
f20114170ce5bb518f17950edb4ef828d980bba0bba01077
235a5c99cd7fae9e2b410ad99c1b1fafea43799d3f1138a8
622b577978afc1346c315f98a18678c8e6d5ccbf82511f74
c93a8eb62278ce7c575ba542b2bcd5e610fa15035906463c
470018af720bc15decf8f7a9643250c9a6548c8efeb394cd
a013f691a7063527fa4e7a4b357081c76656af3cd402a27a
2d48bbc2bd6052c5e67824752a9296cbbc26351616cd6d7e
0e2b2bc81542b95fb86a7fe76cf11c52316937c9aac9123e
e02f6a69d7b2a96a3aa6cd84a9189c2d552f6fb089f216e1
f084724966601afea0017630eeee76cf0b65099356667bc2
71902c8027dca26b265f12709ec21224b5abe8b9ef5750fd
92bf77fcae3c753b768f1289eeb1e899fc8e75a14509a5f9
4c9131da4fb2a9dbc8dadce39d20bdc302a092b5740c414a
ce720011515773e6bd7b4b355c52a7215ad2920f18a1ec14
420ce59c7a0c084e938dd69dfacf59f61ac3ebbd237780c8
635ad5e3696e0d297f3ea8909d42975a5c1eb49a7f4a8466
c6d0de0391867185e00e945075301d33fc1c5c05d2a7d082
fe952dfd723c9b88f1ed4665679b7a13987729fa1c37b0e3
910c9a02ee857c1019702818b6fa2d5c25ed432d08385ba8
101225d103936ad083c5da47c3dce73ce569b62cbaa093bd
b41aef2d0475f46a78a3168c6c8a614170975f82507cf2e4
6caa98612cf0e2ddf58e1ba70daaf79a3ac616280fb48188
74334862b5d8e2a02deb3c24aa90d5339e443fbc412453b8
751053416f74a11311a13e801634fff8fd48649d3921b368
46b15f1200c46251053ec3dfa806dbdf515eb34053a5e0d1
47b9dbb6d85243ffdaf6d95e842986b30d49d95913f21b6a
b619fa683cbbeb8db3d575fc2e261940701a530452b14eef
238c4efe738cecd8346abfdc57707996aef30f9b43d1a577
94ccf4d54b36e7e9d4aa594a7bc426528630a5b8aff296a4
ec016e90ac78727f3c4aa176db472724bda53c07cb8cb696
67dd297408f3d52f22ede88df0b62644dac86da77f009e71
462011b6f9beb976aaf7b38082bcf7d70a91c3c74d2c6e95
73debbba53d5848cdc1e726c047bb0b82c5730d747fa710c
c6eba7d0323b89bbdb0fbad233543848add08dcbfcbd875b
7d9bc0ed11dfc39ab91980d15a95fcd9f5902d25f85ec436
edbbdb9727c3a51310d24895d08c5a90673cb9d514770878
ac42a5a54b029a05be6e6e13d9001a81761d7b40ad1edfe2
191c14b84f0c8cdad3297f2bee552fb089178995208d7185
ee53f01eb9a44de54723ab03918b7361f2eb630a35ce7b81
45e06726b160cfb851e2179017f90e37f4f4dec62f346e33
4d6cd243b10a8460d2e2239182b797420ccc36335a74d23e
60c66572f28b071899547f0aa0b4a271969c3b153e96406b
daa4eb9d8b28a987b1c2c049200634cdc510636b19a64ccd
048c12357868d908dfb979ef3c5c6cf7f6d85053acf1cac4
40a85211345155859f3d2f7268da928f516a65ac6f8c6e08
49d0334d26929f712de2cba070a74752f415313c08166f80
73b9b4130b4a4931bed5ea7e24331ce61b59271eac6c6c01
4ad542cf320f1c01a4bce92a59628789784cf9722d7d476c
7a503a81877d3baca86f8d7179209e4899823433ab3326f3
79ffdceb9859803e365c3de5d24c187ed06b15f04d04ae6a
7ae0ad8d4ded2dee79251ff4f951ecfcabad31d8b4f896ae
394cb48c037481d97cdf1dbd7adef475061b9e77235842e2
1f3b1e37c3d2ead7ab4fe7dd9d5cddd55b2c76d28e6bfc86
5a18017502d827b72fc74d91f13f6f14193b4964c3420e47
d70ca68d05af951cd8ff2052095597d1b4dca557bfb0b40b
dee63735510f6958f4c5bf318421c9b9fac0bc8b3e341a4a
0e9a32e0989483442381f0195e620fea8c5538e42f130bdb
5914446861ce8a3d0d9204dfc9d41edd747de735c3c3fc36
aeb34faf1b5507b32d6d5b49474ea5c71d4ec2aa84a82d93
f1b59c798ab323ea8409ba09709de506bd83699885ce61a5
37dfd65b9a8316b9569875b8bcfc5a8bd65e044a88b2e894
690d6407b1ef9f8d373370bbcb02f7ecf198379774101140
dffb383ee06d8413ac40e2c1ec7bde5548ef07fc8f35ad2f
b321c147c0e0a8a35ee8738ad89326ecad1509bf591b4233
6b35731428ea6d9b480338b90572d21690c2fbb89ebba249
e568cc6d77a0a433937ab4bcf62e49b36a5cf7b3faa0d3ab
13b04172d2261a0c9545a0e3670c1c43105ccab41ce1a726
8fbf0a6531d9250e6bcda0c7ba456441f6d4073bf08de826
9ac60cf60d4bae1dc93b09f374b74b3dec8b1b333397d7cd
41e27260a12cc40a778f8c1ba8bf643ee655871a458e5e1c
8d72c6709ee1da38a65cdfb4f9d90e7348fd8e356c0a8165
33bfe67a3d40e71a5e5351ea5db4ea55df61a018d071074b
60b19bbfd875f79ca168f6db761d192ab710f9b5f395de89
120cb783c796fbedbc76f04cf9be3318e54a63cd642c4401
3c8e9fef2eae8f49aae38b7314a3425b99c3ca8b051e8293
4c7891d780eb3f45e8c4e5bf14fd9ed6c0bf898fb159b329
b5b0eb150f44a4d7641b9adf9267ca0c2492ea46626449b3
ddfed65e5495d0257b22a9537993c3453d8590cc94b8e0d6
```

## Appendix B Prepared artifact checksums

Verify these artifacts before transferring or running the pilot. The runner performs its own source and input checks as well.

| Artifact | SHA256 |
| --- | --- |
| `preparation/pilot_ids.json` | `9bba2a985f87538d78d4db94c67888571a9042adac26390910916f5522d31cf0` |
| `preparation/pilot_inputs.jsonl` | `4b77053e80b003ce9a3ad22c1baf10827989785f266fe1ae90c2553951dd3a1b` |
| `preparation/eligible_ids.json` | `1806d29301f8bdc72336d6a435e895764465525a1033922d005993cd0429c30f` |
| `preparation/excluded_ids.json` | `3a646dfe3ba00b81e14d005927c4ff9c26e0e0a2e31221a83145c02cca7aba33` |
| `preparation/input_manifest.jsonl` | `c650db8da8b46a6ac5d95ab178b57679a2df2faadf89836bd745c159934d07f1` |

Use the protocol and runner hashes written into each real run's metadata as the provenance for that run. A source audit, unit test, tokenizer preparation, or synthetic CPU check is not evidence that the real ten-question CUDA pilot completed.
