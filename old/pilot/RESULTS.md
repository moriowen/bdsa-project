# Historical pilot protocol — outputs withdrawn

No pilot predictions, scores, result tables, or failure examples are published in this folder. They were withdrawn at the owner's request and remain in the local archive.

## Historical controlled settings

| Item | Setting |
|---|---|
| Model | Meta-Llama-3-8B-Instruct, revision `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2` |
| Factory | `94255b6fe5127117f2e7f3b6d7ca7bd155ba9ab0` |
| Dataset | LongBench v1 `multifieldqa_en`; ten frozen length-stratified inputs |
| Methods | FullKV, SnapKV, PyramidKV, Factory Ada-SnapKV, Factory HeadKV-R2 |
| Precision/layout | BF16, native KV-head storage, GQA mean aggregation |
| Generation | Greedy, batch 1, 1–64 new tokens; frozen EOS IDs |
| Compressed capacity | Common nominal `max_capacity_prompt=128`; not an equal-measured-byte guarantee |
| Other settings | Recent window 8; maxpool kernel 7; no merging; Pyramid beta20; Ada floor0.2/normalization; Head beta1.01/fixed importance input |
| Isolation | Independent method processes and fresh cache for every question |

The original GPU configuration is [workspace/ice/pilot_config.json](workspace/ice/pilot_config.json). This runner records shape/storage measurements but does not supply the required retained-position diagnostics of the replacement main experiment. It is retained as historical source, not the current analysis pipeline.

See [history](HISTORY.md) and [reproduction](REPRODUCE.md). Exact data/token inputs and model metadata remain available, but old runtime results and scores are intentionally absent.
