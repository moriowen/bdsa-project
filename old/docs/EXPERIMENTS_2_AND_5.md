# Experiments 2 and 5: budget sweep and users per GPU

| | |
|---|---|
| Status | Plan only. Nothing in this file has run. |
| Written | 2026-11-12 |
| Source | "KV Cache Compression Study: Project Plan" (2026-11-07), experiments 2 and 5 |
| Builds on | `main_16mib_trace_20261103` (ICE job 6788672). That run stays unchanged. |
| Methods | FullKV, SnapKV, PyramidKV, Factory Ada-SnapKV, Factory HeadKV-R2. All five in both experiments. |
| Hardware | PACE ICE, one A100 80GB per job, same runtime lock as the completed run |

Experiments 1, 3 and 4 from the project plan are out of scope here.

## 1. What the two experiments answer

Experiment 2 asks: at what memory budget does each method start to fail, and which questions need the most memory? The completed run measured one point, about 16 MiB. That is 9.5% of the shortest prompt and 1.6% of the longest, so it cannot show where any method breaks.

Experiment 5 asks: what does compression buy in serving? The completed run answered one request at a time, with tracing on. Its timings include tracing overhead, and at batch size 1 the model weights dominate the bytes read per decode step. The memory saving has not been turned into a measured number of users or tokens per second.

Together they give, for each method and budget, a quality number (Experiment 2) and a serving number (Experiment 5). The recommendation in Section 6 uses both.

## 2. Shared setup on PACE ICE

### Experiment IDs and workspaces

Each experiment gets its own ID and its own copy of `main/workspace` on ICE scratch, without `runs/`:

- `exp2_budget_sweep_<UTC timestamp>`
- `exp5_serving_<UTC timestamp>`

The timestamp is the submission time, as in `main/REPRODUCE.md` §5. A crash or timeout resumes under the same ID with identical settings. Any change to code, config or runtime after submission gets a new ID. No answer from the completed run or the pilot is merged into either experiment.

`vendor/` stays byte-identical to the pinned Factory commit in both workspaces. Every change to Factory behavior lives in a separate overlay module that the runner applies at load time, so the existing Factory hash checks still pass and the patch has its own hash.

### Environment

Both workspaces use the runtime from `main/workspace/ice/runtime_lock.json`: modules `gcc/12.3.0`, `cuda/12.1.1`, `python/3.11.9`; PyTorch 2.4.1+cu121, Transformers 4.44.2, FlashAttention 2.6.3, and the pinned `tiny_pkg` wheel. Build the virtual environment once on scratch by following `main/REPRODUCE.md` §4 and point `BDSA_VENV` at it from both workspaces. Restore the Factory Git identity (§3) in each workspace. Download the weights once with `prepare_weights.py` and point `BDSA_MODEL_PATH` at them.

Every GPU job requests `--gres=gpu:a100:1 --constraint='A100-80GB&cuda13'`, 4 CPUs and 64 GB of host memory, like `ice/experiment.sbatch`. The runner still enforces the recorded GPU, driver and runtime. If ICE has changed the driver since November 4, the runner stops. In that case the new driver is recorded and the experiment is documented as a different environment rather than an exact replay.

### Storage and collection

Large outputs (traces, per-step timings) stay on ICE scratch while jobs run. After each job, `rsync` the run directory and Slurm logs to a local copy outside this Git checkout, then run the offline audits there. Only small summaries, configs and code come into the repository. After adding them, run `python3 tools/rebuild_manifests.py` and `python3 tools/verify_package.py`.

### Rules fixed before any GPU run

The decision rules in Section 6 and the definitions in Sections 3.6 and 4.7 are fixed when this file is committed. Results do not change them. Any later change is recorded as a dated amendment with its reason.

## 3. Experiment 2: budget sweep

### 3.1 Outputs

- An F1-against-budget curve for each method, with paired 95% intervals against FullKV at each level.
- A critical budget for each question and method: the smallest level at which the answer still matches FullKV.
- A table of the features that the high-budget questions share.
- Retained-position traces for every compressed answer, for later use by Experiments 1 and 4.

### 3.2 Design

Fixed, as in the completed run: the 92 frozen `multifieldqa_en` questions from `preparation_main/`, the Llama-3-8B-Instruct revision, BF16, FlashAttention 2, greedy decoding with at most 64 new tokens, batch size 1, one process per method, `window_size` 8, `kernel_size` 7, max pooling, and native KV-head storage with mean GQA score reduction.

Changed: the budget. Every compressed method runs at six levels, each a fraction of the question's own input length:

| Level | Rows per head, shortest prompt (1,345 tokens) | Longest prompt (8,079 tokens) | Prefill K/V, longest prompt |
|---|---:|---:|---:|
| 50% | 673 | 4,040 | 505 MiB |
| 25% | 336 | 2,020 | 252 MiB |
| 10% | 134 | 808 | 101 MiB |
| 5% | 67 | 404 | 50 MiB |
| 2.5% | 34 | 202 | 25 MiB |
| 1% | 13 | 81 | 10 MiB |

One "row" across all 32 layers and 8 KV heads costs 32 × 8 × 128 × 2 × 2 bytes = 0.125 MiB. FullKV for the longest prompt is 1,010 MiB.

The byte target comes from SnapKV. For question length L and level p, SnapKV keeps c = round(p × L) rows per head (the 8-row window included), so the target is 0.125 MiB × c. Ada-SnapKV uses the same c, because its per-layer total equals SnapKV's. PyramidKV and HeadKV get the capacity setting whose measured bytes come closest to the target. A new offline script computes these settings with the length formulas the runner already uses (`expected_lengths` and `headkv_expected_lengths` in `run_pilot.py`). At the 16 MiB point those formulas give back the settings the completed run used: PyramidKV 117 and HeadKV 120.

The completed run held every method within ±0.5% of the target. That is not reachable everywhere in this sweep. I ran the length formulas for all 92 prompts at all six levels:

| Level | PyramidKV prompts over ±0.5% (worst) | HeadKV prompts over ±0.5% (worst) |
|---|---|---|
| 50% | 0 | 92 (9.5%) |
| 25% | 0 | 0 |
| 10% | 0 | 0 |
| 5% | 8 (0.7%) | 0 |
| 2.5% | 20 (1.8%) | 0 |
| 1% | 51 (7.7%) | 6 (30.5%) |

PyramidKV fails at small budgets because its integer layer step rounds to zero, so every layer gets the same length and the total moves in coarse jumps. HeadKV fails at 50% because large heads clip at the prompt length, and the nearest capacity setting is still about 9% off. The run does not hide this. Each cell runs at the nearest setting, records its measured bytes and deviation, and is marked "unmatched" if it is outside ±0.5%. Section 3.6 says how unmatched cells enter the comparison.

The 1% level is reported with a warning. On the shortest prompt it keeps 13 rows per head, and the 8-row window takes most of them.

Tracing stays on for the compressed methods, as in the completed run. Saved traces take about 2.2 MB per answer, so the sweep needs about 5 GB on scratch.

### 3.3 Code changes (in the Experiment 2 workspace)

| File | Change |
|---|---|
| `sweep_capacity.py` (new) | Offline solver. Writes `preparation_sweep/capacity_table.json`: for each question, method and level, the capacity setting, expected bytes, target bytes, deviation, and a matched/unmatched flag. Hashed into the run's provenance. |
| `ice/sweep_config.json` (new) | Copy of `main_config.json` with a `budget_sweep` section: levels, the budget rule, the capacity-table hash, and the per-cell tolerance policy. |
| `run_pilot.py` | New `--budget-level` argument. Sets `max_capacity_prompt` on every attention layer before each question from the capacity table, and rebuilds the HeadKV head table for that capacity. Factory rebuilds its KV cluster from the layer config on every prefill (`init_snapkv` and the others in `pyramidkv_utils.py`), so a per-question setting takes effect. `check_prefill_budget` checks the per-question target from the table instead of the fixed 16 MiB. Each result row records the level, capacity and measured bytes. |
| `ice/run_sweep.py` (new) | Orchestrator based on `ice/run_experiment.py`: smoke, calibration gate, then main, one subprocess per method and level. |
| `ice/sweep.sbatch` (new) | Slurm array script, one task per method. |
| `audit_trace_experiment.py` | Accepts per-question capacities from the table instead of one fixed capacity. |
| `score_sweep.py` (new) | Official LongBench F1 with the pinned scorer, per method and level. |
| `bootstrap_f1.py` (new) | Paired bootstrap. The repository has no bootstrap code, and the intervals in the project plan were computed outside it. |
| `tests/test_sweep_capacity.py` (new) | CPU tests: the solver gives back 117 and 120 at 16 MiB, the table covers every cell, and the deviations match the table above. |

### 3.4 Checks before the main run

1. **CPU tests** on a laptop: the new unit tests plus the existing suites from `CLAUDE.md`.
2. **Bootstrap check.** `bootstrap_f1.py` run on the completed run's scores must give back the published 16 MiB intervals, for example HeadKV -4.9 to +2.4. If it does not, the method is wrong and nothing proceeds.
3. **GPU smoke job.** The shortest question, five methods, six levels. Checks capacities, measured bytes and trace validity.
4. **Calibration gate.** The 10 frozen calibration questions at every level and method, then 3 representative repeats. It passes when every matched cell is within ±0.5%, every unmatched cell sits at the deviation the table predicted, and the repeats are token-identical. Main runs only after the gate passes, as in the completed run.
5. **FullKV identity.** FullKV runs again inside this ID. Its 92 answers must be token-identical to the completed run's FullKV answers. If any differs, the environment has changed. The comparison then stays inside this ID only, and the difference is recorded.

### 3.5 ICE jobs

| Job | What it does | Resources | Time limit | Starts after |
|---|---|---|---|---|
| setup | Copy workspace, restore Factory Git, `run_pilot.py --validate-only` | CPU job | 1 h | Code and tests pass locally |
| smoke | Shortest question, 5 methods × 6 levels | 1 A100 | 1 h | setup |
| calibrate | 10 questions × 4 methods × 6 levels, 3 repeats, then FullKV | 1 A100 | 2 h | smoke, `afterok` |
| main (array 0 to 4) | One task per method. FullKV: 92 answers. Each compressed method: 92 × 6 = 552 answers | 1 A100 per task | 3 h per task | calibrate, `afterok` |

Chain the jobs with `sbatch --dependency=afterok:<job id>`. Never submit a second copy while the same ID is pending or running. Check progress with `squeue`, `sacct -j <id> --format=JobID,State,ExitCode,Elapsed` and the run's `batch_status.json`.

### 3.6 Analysis

1. **F1 curve.** Official F1 per method and level, with a paired bootstrap 95% interval for (method minus FullKV): 10,000 resamples over the 92 questions, fixed seed, percentile intervals.
2. **Method pairs.** The same interval for each of the 10 method pairs at each level. That makes 60 intervals, so about 3 may exclude zero by chance. The report says so next to the table.
3. **Unmatched cells.** The main comparison at a level uses only questions where both methods are matched. A second table uses all cells. If the two disagree, the conclusion at that level is "not settled". HeadKV at 50% is entirely unmatched, so it appears only in the second table.
4. **Critical budget.** For each question and method, the smallest level at which the answer is token-identical to FullKV's and stays identical at every higher level. A secondary version uses "F1 at least FullKV's F1" instead of token identity. A question that fails at 50% gets "above 50%". The report counts questions whose match is not monotone in the budget (for example, matching at 5% but not at 10%).
5. **Breaking point.** The largest level at which a method's F1 falls more than 2 points below FullKV, as defined in the project plan.
6. **What hard questions share.** Compare the critical budget with automatic features: prompt length, relative position of the reference answer in the context, how many times it occurs, and answer length. Answer positions come from the verified derived alignment (`review/trace_retention_metrics.py` and `review/trace_failure_candidates/ALIGNMENT_CORRECTION.md`), not from the saved `input_maps` text, which undercounts evidence. A reference with no match in the context is reported as "evidence not located". These are correlations only. F1 stays a word-overlap score, not correctness.

### 3.7 Cost

The completed run took 43 min 41 s for 525 answers, including tracing, validation and audits, or at most about 5 s per answer. Experiment 2 has about 2,650 answers (2,208 compressed, 92 FullKV, plus smoke and calibration), so it needs at most about 3.7 GPU-hours. Split across five array tasks, each takes about an hour once it starts. Queue time on ICE is not included.

## 4. Experiment 5: users per GPU

### 4.1 Outputs

For each method, budget and prompt length:

- the most users one A100 80GB can hold before running out of memory;
- decode throughput (generated tokens per second, all users together) at each batch size;
- time per output token at each batch size;
- time to first token for one request, including the compression step;
- measured KV bytes per user, compared with the bytes predicted from the row count.

### 4.2 Why the existing runner cannot measure this

- It runs batch size 1 only.
- Tracing adds overhead to every timing.
- Factory's Ada-SnapKV and HeadKV code supports batch size 1 only. `pyramidkv_utils.py:1058` and `:1203` assert `bsz == 1`, and the flattened cache's `update` method asserts `bs == 1`. These two methods store a different number of rows per head in one flat buffer and run decode attention with `flash_attn_varlen_func`, one variable-length sequence per head.
- Hugging Face `generate` with a batch pads prompts on the left. SnapKV's top-k step can then select pad rows, which changes what each method keeps.

### 4.3 Design

A new benchmark script measures decode capacity without padding and without changing what any method keeps:

1. **Prompts.** Fixed lengths of 4,096 and 8,000 input tokens. Each prompt starts from a frozen main question whose input is at least that long. Context tokens are removed from the end of the document until the prompt has exactly the target length, and the template, question and `Answer:` tail stay intact. A batch larger than the number of eligible questions reuses prompts in a fixed order. These prompts are a speed workload only. They are never scored and never mixed with Experiment 2.
2. **Prefill one request at a time.** Each request runs the same Factory prefill and compression as Experiment 2, at batch size 1. This gives each request exactly the cache it would have alone.
3. **Stack.** The per-request caches are joined into one batched cache. For FullKV, SnapKV and PyramidKV, every request with the same length and budget has the same per-layer lengths, so the caches stack on the batch axis. For Ada-SnapKV and HeadKV, the flat buffers are concatenated, and the per-head lengths and cumulative offsets are rebuilt for batch × heads sequences.
4. **Batched greedy decode.** A plain decode loop: one forward pass per step for the whole batch, argmax, append. Every request generates exactly N tokens and ignores end-of-sequence, so every run does the same work.
5. **Timing.** CUDA events around every decode step and around each prefill. One warm-up run is discarded, then 3 timed repeats. Report the median and the range. Tracing is off.

Grid:

| Factor | Values |
|---|---|
| Method | FullKV, SnapKV, PyramidKV, Ada-SnapKV, HeadKV-R2 |
| Prompt length | 4,096 and 8,000 tokens |
| Budget (compressed methods) | 2.5%, 10% and 25% of the prompt, byte-matched as in Experiment 2 |
| Output length N | 64, 256 and 512 tokens |
| Batch size | 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, then doubling up to the most users that fit |

The budgets match three Experiment 2 levels, so each serving number has a quality number at the same level. At 8,000 tokens they mean 200, 800 and 2,000 rows per head: 25, 100 and 250 MiB per user before decoding.

**Most users.** A binary search over batch size, capped at 2,048, finds the largest batch that completes prefill, stacking and N decode steps without a CUDA out-of-memory error. The largest value found is then confirmed once in a fresh process, because a failed attempt can fragment the allocator. A simple prediction comes with it: (free memory after weights) ÷ (bytes per user, prompt rows plus N generated rows). For example, at 8,000 tokens and N = 512, a FullKV user needs about 1,064 MiB and a SnapKV user at 2.5% needs about 89 MiB. Generated tokens add 0.125 MiB each for every method, so at small budgets the decode growth (64 MiB for 512 tokens) can be larger than the compressed prompt itself.

### 4.4 Code changes (in the Experiment 5 workspace)

| File | Change |
|---|---|
| `bench_prompts.py` (new) | Builds the fixed-length prompts and writes them with hashes in the frozen-input format. |
| `serve_bench.py` (new) | Per-request prefill, cache stacking, batched decode loop, CUDA event timing, out-of-memory search, JSONL output. |
| `batched_flatten_patch.py` (new) | Overlay applied at load time, not an edit to `vendor/`. It lets the Ada-SnapKV and HeadKV decode path take a batch: the flat cache update and the varlen attention call take batch × heads sequences, with per-request head lengths. It reuses the pinned `update_flatten_view` kernel if the correctness checks below pass. Otherwise it uses a plain PyTorch copy, and the report says which one ran. |
| `ice/serve_config.json` (new) | Grid, budgets, capacity settings, repeats, tracing off. |
| `ice/serve.sbatch` (new) | Slurm array script, one task per method and prompt length. |
| `analyze_serving.py` (new) | Summary tables and plots. |
| `tests/test_serve_stack.py` (new) | CPU tests for prompt building, cache stacking and offset rebuilding on small random tensors. |

### 4.5 Correctness checks before any timing

The batched path must keep each method's behavior, or the serving numbers describe a different method.

1. **Batch-size-1 identity.** For every method and budget, the decode loop at batch size 1 gives token-identical output to the existing `run_pilot.py` path on 10 frozen main questions with N = 64.
2. **Cache identity.** After stacking, the cache slice for each request is byte-identical to its batch-size-1 cache.
3. **First-step agreement.** At batch size 8, each request's first-step logits match its batch-size-1 logits within BF16 tolerance, and the first greedy token matches. Later tokens can diverge because BF16 matrix products depend on batch shape. The report gives the divergence rate but does not use it as a pass condition.
4. **Ada-SnapKV and HeadKV patch.** The same three checks run with the overlay patch. If the pinned kernel fails them, the PyTorch fallback runs instead and must pass them.

### 4.6 ICE jobs

| Job | What it does | Resources | Time limit | Starts after |
|---|---|---|---|---|
| setup | Copy workspace, build prompts, `--validate-only` | CPU job | 1 h | Code and tests pass locally |
| correctness | Checks 1 to 4 for all methods and budgets | 1 A100 | 2 h | setup |
| capacity (array 0 to 9) | Most-users search, one task per method and prompt length | 1 A100 per task | 2 h per task | correctness, `afterok` |
| timing (array 0 to 9) | Batch-size grid × N × 3 repeats, one task per method and prompt length | 1 A100 per task | 3 h per task | capacity, `afterok` |

Slurm gives each job a whole GPU, but other jobs can share the node's CPUs and PCIe bus. Every result row records the node name, GPU clocks, driver, and other jobs on the node at start. If timings on one node differ from the others, that node's results are rerun on another node under the same ID. `--exclusive` would remove the sharing, but it may wait much longer in the queue. Use it only if the timing repeats disagree.

### 4.7 Analysis

1. Users per GPU for each method and budget, and the ratio against FullKV at the same prompt and output length. Measured values appear next to the predicted values.
2. Throughput and time per output token against batch size. Methods are compared at batch size 1, 64, and their own maximum.
3. Time to first token for each method against FullKV. The difference is the cost of scoring and selecting rows during prefill.
4. Ada-SnapKV and HeadKV results come with a note: the pinned Factory decode path copies the whole flat cache on every step. A difference in their speed can come from this implementation, not from the allocation idea.

### 4.8 Cost

No batched timing exists for this setup yet, so this is a rough estimate: about 1 GPU-hour for prefills and 7 to 11 GPU-hours for decode timing, about 8 to 12 GPU-hours in total across ten array tasks. The capacity jobs will show the real batch sizes. If the estimate looks too high, the first cut is N = 256 at 4,096 tokens.

## 5. Order and timeline

| Week of | Work |
|---|---|
| Nov 16 | Write the Experiment 2 code and tests. Check the bootstrap against the 16 MiB intervals. Build the shared environment on ICE. Submit setup, smoke and calibration. |
| Nov 23 | Run the Experiment 2 main array. Write the Experiment 5 code and tests in parallel. Submit Experiment 5 setup and correctness. |
| Nov 30 | Analyze Experiment 2. Run the Experiment 5 capacity and timing arrays. |
| Dec 7 | Analyze Experiment 5. Write the combined results. |

The two experiments use different workspaces and IDs, so their jobs can wait in the queue at the same time.

## 6. Combining the results

For each method and budget, the final table puts Experiment 2's F1 and interval next to Experiment 5's users per GPU and throughput at that budget. The rules below come from the project plan and are fixed now:

1. Method A beats method B at a budget only if the paired 95% interval of (A minus B) excludes zero.
2. If neither beats the other, they are tied on quality. The choice then goes by serving gain, then by engine fit (whether the method needs a different row count per layer or per head).
3. Each workload is reported on its own and never averaged together. These two experiments cover only single-document QA on `multifieldqa_en`.

A tie is a valid result.

## 7. Who does what

| Step | Who |
|---|---|
| Write all code, configs, Slurm scripts and tests in this repository, and run the CPU tests locally | Claude |
| Copy each workspace to ICE, build the environment, submit jobs, `rsync` results back | You (Claude can do this too, if this session has SSH access to ICE) |
| Run the offline audits, scoring, bootstrap and analysis on the collected runs, and write the results | Claude |
| Approve this plan before code starts, and approve each GPU submission | You |
| Assign owners, as the project plan's open question asks | Team |

## Amendment 1 (2026-11-12, before any answer was generated)

The user asked to use any available ICE GPU rather than wait for an A100 80GB, and to finish Experiment 2 first. These changes follow from that request and from what ICE allows today:

- **GPUs.** Jobs accept A100 80GB, A100 40GB, A40 or L40S on partitions `ice-gpu` and `coc-gpu`. All four are compute capability 8.x, so the pinned `tiny_pkg` kernel (built for sm_80) and FlashAttention 2.6.3 run unchanged. The runtime check for exactly sm_80 is relaxed to 8.x, and every answer records its GPU. H100 and H200 (sm_90) are also accepted. The pinned `tiny_pkg` wheel holds only an sm_80 binary with no PTX, so on sm_90 the jobs load a rebuild of the same pinned Factory source (`csrc/`, unchanged) with an added sm_90 target, SHA-256 `9c102b9c…41d1e8dd`. The runner checks that hash, and the exact copy test in `verify_cuda.py` runs in every task. sm_8x GPUs keep the pinned binary. Blackwell is excluded, because PyTorch 2.4.1 does not support it.
- **Same GPU for every comparison.** Each Slurm task runs one budget level for all five methods, FullKV included. FullKV therefore runs six times, once per level, and every paired comparison stays on one GPU. The critical budget compares each level with the FullKV from the same task.
- **No separate calibration phase.** The runner's byte check runs on every answer: measured bytes must equal the prediction for that question's capacity (±0.5%, wider for Ada-SnapKV head rounding). Three questions (orders 1, 46, 92) are repeated per method at the end of each task to check determinism.
- **Weights.** ICE has no Hugging Face token. Each job downloads the four shards from `NousResearch/Meta-Llama-3-8B-Instruct` at revision `53346005`. The Hub reports SHA-256 values identical to the pinned manifest, and the runner checks every hash before use. Tokenizer and config files come from the frozen `model_metadata/`.
- **Storage.** ICE scratch is 98% full, so the environment and run outputs live in ICE home, and weights go to node-local disk for each job. Traces stay on ICE. Only result rows and logs come back to the repository.
- **Factory copy.** The repository's Factory folder omits data files, so the Factory Git check fails until they are restored. Setup restores them from the pinned commit. No Factory source file differs.
- **Ada-SnapKV byte check (fixed during the run).** Ada-SnapKV's floor is `int(base × 0.2)` rows per head, so its designed total is below SnapKV's whenever `base × 0.2` is not a whole number (up to about 1.2% at small budgets; zero at 16 MiB, where `base × 0.2 = 24`). The first version of the sweep's byte check assumed SnapKV's total and rejected 12 Ada-SnapKV answers at levels 1%, 2.5% and 5%. The check now uses Ada-SnapKV's own design total with the frozen runner's rounding allowance (half a row per head per layer). It is a validation change only. Answers that passed are unchanged, and the rejected questions are rerun on the same GPU model as the rest of their level. Each result row records the hash of the runner version that produced it.
- **Bootstrap.** `score_sweep.py` gives back the published 16 MiB intervals (HeadKV -4.9 to +2.4; others within 0.2 points, as expected from a different random seed).
- **Experiment 5 prompt lengths.** Only one frozen input has 8,000 tokens or more, so the long length is 7,680 tokens (7 distinct prompts). The short length stays 4,096 (52 prompts). Output lengths are 64 and 512 tokens.
- **Experiment 5 GPU.** All timing rows ran on L40S (48 GB), one GPU model for every method, so users and speed compare directly. No A100 80GB was used.
- **Experiment 5 overlay fix.** The first decode overlay for Ada-SnapKV and HeadKV kept a reference to each user's prompt cache in the cache object, which roughly doubled their memory per user. Their correctness checks and timing were rerun after the fix. The faulty rows are kept on ICE in `invalid_overlay_v1/` and are not used.
- **Experiment 5 batching.** Prefill runs once per distinct prompt. Larger batches repeat those caches in a fixed order. The caches wait in CPU memory, so they do not reduce the measured GPU capacity.

## 8. Limits and risks

- **Scoring window.** The last 8 prompt tokens are `?\n`, `Answer`, `:` and 5 chat-template tokens, so the window that scores rows holds almost none of the question. This does not change either experiment, but it matters when explaining which rows a method keeps.
- **Byte matching** is not exact at every level (Section 3.2). Cells are marked and analyzed separately rather than dropped.
- **Static batching.** All users start together and end together. Engines such as vLLM add and remove requests at every step and store cache in pages. Experiment 5 measures the capacity of this Factory implementation, not of a production engine.
- **Prefill memory.** Prefilling one request at a time measures decode capacity. A server that prefills many requests at once also needs room for full-length activations, and this experiment does not measure that.
- **Implementation effects.** The methods use different attention code paths, and these are Factory implementations, not paper reproductions. A gap between methods is not only the effect of the allocation rule.
- **Model and task.** One model, one task, 92 questions. Each level has the same sample-size limit as the 16 MiB run.
- **Environment drift.** If ICE changed drivers or modules after November 4, the runtime lock stops the run. Re-locking means a documented new environment, and the FullKV identity check (Section 3.4) shows whether the answers moved.
