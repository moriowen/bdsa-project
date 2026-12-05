# What was done during the pilot

The earlier pilot's numerical outputs and result-bearing records were withdrawn from GitHub on November 3, 2026, at the project owner's request. A verified local archive preserves them. This page explains the procedure and design history without presenting those outputs as current results.

## Preparation

The project fixed Meta-Llama-3-8B-Instruct, its tokenizer/chat template, a pinned KVCache-Factory revision, and LongBench v1 `multifieldqa_en`. The original plan included FullKV, StreamingLLM, H2O, SnapKV, and PyramidKV. The stock Factory runner's data-file and prompt-truncation behavior motivated a dedicated runner that consumes frozen, untruncated input-token sequences.

Input preparation counted the final formatted token sequences. Of 150 source questions, 92 satisfy `input_tokens + 64 <= 8192`; 58 are excluded identically across methods. Ten pilot inputs were selected by length and ID without consulting answers or scores. The exact inputs and preparation hashes remain under `workspace/preparation/`.

Native KV-head storage and mean GQA score aggregation were selected to keep stored-head layout aligned with FullKV. The original [English plan](workspace/KV_Cache_Experiment_Plan_EN.md) and [early configuration](workspace/pilot_config.json) document this preparation stage.

## Feasibility and ICE setup

Preparation included small synthetic CPU checks and a bounded real-model CPU feasibility attempt that was cancelled during generation. The CPU launchers are retained for historical context, not as a request to resume local inference. Its exact runtime runner was not separately recovered; `workspace/run_pilot.py` is the later GPU-pilot runner.

The experiment moved to ICE with GCC 12.3.0, CUDA 12.1.1, and Python 3.11.9. Setup included a Ninja package-metadata repair, model-weight hash checks, numerical CUDA-kernel checks, and isolated GPU method processes. These preparation/build scripts remain in `workspace/ice/`.

## Final GPU-pilot design

The GPU pilot compared FullKV, SnapKV, PyramidKV, Factory Ada-SnapKV, and Factory HeadKV-R2 using BF16 and FlashAttention2. Its batch procedure was: check runtime/weights/kernels, run a shortest-question smoke check for each method, run the ten frozen questions for each method, repeat three representative questions, and score using the pinned official QA F1 functions.

The final set contrasts uniform capacity, layer-dependent capacity, input-dependent head allocation, and fixed importance-based head allocation. This is a retrospective explanation of the comparison's value; the preserved planning record does not provide a complete contemporaneous reason for replacing StreamingLLM and H2O.

The historical pilot set nominal capacity 128 for every compressed method. Equal nominal values do not necessarily mean equal K/V storage for these implementations. The later main protocol therefore uses method-specific settings and verifies measured bytes against a common target.

## Why a replacement experiment is required

The former observation design recorded cache shape and storage but did not log original retained token positions. The project now requires position-to-source mapping, selection scores, and allocation traces for the full comparison. Prior results and selected examples are retained locally only; the replacement run supplies the dataset for future shared failure analysis.
