# Experiment A — results

Run `expA_128_20261125_v1`, Slurm job **7325778**, completed on November 25, 2026 (America/New_York). Only this new run is summarized. The collection audit passed: **250 reference answers, 250 matching traces, and 1,250 matching timing runs**. Human correctness review is **pending**; no causal mechanism is established.

## What the data show

- **Smaller KV did not guarantee faster answers in this implementation.** The planned task-level mean generation time was higher than FullKV in 18 of 20 compressed-method/task pairs. The exceptions were SnapKV and HeadKV-R2 on MultiFieldQA-en, which also generated fewer tokens on average. This concerns complete-answer generation under this setup, not a universal claim about these algorithms.
- **Quality differences depended on the task.** HotpotQA mean F1 was 55.71 for all methods. On Qasper, FullKV scored 36.54; SnapKV, PyramidKV and Ada-SnapKV scored 22.90–23.83, while HeadKV-R2 scored 33.55. On MultiNews and LCC, every compressed method had a lower mean automatic score than FullKV.
- **Keeping the same average KV budget did not make the outputs equivalent.** On MultiFieldQA-en, HeadKV-R2's mean F1 was 40.45 versus FullKV's 40.12; this small descriptive difference is not evidence of superiority.
- **KV savings and total GPU-memory savings are different quantities.** Compressed prefill K/V was 15.9951–16.0044 MiB. The model and temporary tensors still account for most peak allocated memory.

## Automatic answer quality

Arithmetic mean over 10 inputs per task; all scores are displayed on a 0–100 scale. The first three tasks use QA F1, MultiNews uses ROUGE-L, and LCC uses code edit similarity. These metrics are **not** combined into an overall accuracy. FullKV is a comparator, not ground truth.

| Task | FullKV | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---:|---:|---:|---:|
| MultiFieldQA-en | 40.12 | 32.10 | 34.12 | 38.24 | 40.45 |
| HotpotQA | 55.71 | 55.71 | 55.71 | 55.71 | 55.71 |
| Qasper | 36.54 | 23.80 | 23.83 | 22.90 | 33.55 |
| MultiNews | 27.92 | 19.76 | 20.61 | 21.78 | 22.95 |
| LCC | 55.60 | 41.10 | 45.20 | 41.90 | 44.00 |

![Quality and latency](figures/quality_latency.png)

## Generation time

For each input and method, the primary time is the **median of five synchronized wall-time measurements**. Following the plan, the primary table below is the **arithmetic mean of those 10 per-input median times**, in seconds. It includes prefill, KV compression and complete answer generation; it excludes loading, tokenization, input transfer, scoring and trace I/O.

| Task | FullKV | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---:|---:|---:|---:|
| MultiFieldQA-en | 0.898 | 0.810 | 0.986 | 0.981 | 0.768 |
| HotpotQA | 0.584 | 0.617 | 0.618 | 0.661 | 0.621 |
| Qasper | 1.124 | 1.954 | 1.247 | 2.206 | 1.241 |
| MultiNews | 11.187 | 11.348 | 12.656 | 13.164 | 11.302 |
| LCC | 2.130 | 2.452 | 2.458 | 2.566 | 2.543 |

As a secondary description, the following table preserves pairing: first calculate `FullKV time / method time` on each input, then take the median of the 10 ratios. A value above 1× means faster. This differs from a ratio of task-level mean times. All 20 compressed-method/task median paired ratios are below 1×, even though the primary mean time improves for two pairs: means and medians respond differently to large changes on a few inputs.

| Task | FullKV | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---:|---:|---:|---:|
| MultiFieldQA-en | 1.000× | 0.949× | 0.928× | 0.870× | 0.918× |
| HotpotQA | 1.000× | 0.966× | 0.967× | 0.897× | 0.944× |
| Qasper | 1.000× | 0.932× | 0.867× | 0.697× | 0.906× |
| MultiNews | 1.000× | 0.975× | 0.795× | 0.865× | 0.927× |
| LCC | 1.000× | 0.867× | 0.866× | 0.828× | 0.835× |

Answer lengths differ, so total-time differences cannot be attributed to cache computation alone. Mean generated token counts (including stop tokens) were:

| Task | FullKV | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---:|---:|---:|---:|
| MultiFieldQA-en | 15.0 | 10.5 | 15.5 | 13.8 | 8.6 |
| HotpotQA | 3.6 | 4.0 | 4.0 | 4.0 | 3.6 |
| Qasper | 25.8 | 45.7 | 25.6 | 50.2 | 24.2 |
| MultiNews | 365.8 | 317.1 | 352.7 | 356.2 | 305.0 |
| LCC | 64.0 | 64.0 | 64.0 | 64.0 | 64.0 |

All 50 LCC answers reached the 64-token limit, providing an equal-output-length comparison in this sample; compressed-method paired speedups there were 0.828–0.867×. LCC scoring extracts the official first acceptable code line, while generation timing covers all 64 generated tokens. This is not a functional correctness test.

## K/V storage and GPU allocation

The 16 MiB target applies **immediately after prefill**, not throughout decoding. Every compressed reference/trace passed the ±0.5% logical and unique-storage byte gate. Decode grows the cache. FullKV remains uncompressed.

Mean prefill K/V storage, MiB:

| Task | FullKV | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---:|---:|---:|---:|
| MultiFieldQA-en | 627.94 | 16.00 | 16.00 | 16.00 | 16.00 |
| HotpotQA | 674.30 | 16.00 | 16.00 | 16.00 | 16.00 |
| Qasper | 515.25 | 16.00 | 16.00 | 16.00 | 16.00 |
| MultiNews | 308.88 | 16.00 | 16.00 | 16.00 | 16.00 |
| LCC | 317.77 | 16.00 | 16.00 | 16.00 | 16.00 |

Mean peak PyTorch allocated memory from trace-disabled reference runs, GiB:

| Task | FullKV | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---:|---:|---:|---:|
| MultiFieldQA-en | 19.226 | 18.621 | 18.621 | 18.621 | 18.621 |
| HotpotQA | 19.534 | 18.890 | 18.890 | 18.890 | 18.890 |
| Qasper | 18.457 | 17.968 | 17.968 | 17.968 | 17.968 |
| MultiNews | 17.064 | 16.772 | 16.772 | 16.772 | 16.772 |
| LCC | 17.124 | 16.823 | 16.823 | 16.823 | 16.823 |

![K/V and GPU allocation](figures/memory.png)

This peak includes the model, inputs and temporary tensors. It is not total device VRAM usage, and does not include tracing overhead. Reserved allocation and per-input/final-cache values are available in the complete condition table.

## Shorter versus longer selected inputs

Each task has five inputs from each half of its eligible length distribution. These are different questions/documents, so difficulty and content also differ. The table uses a paired difference against FullKV **on the same input** before averaging within each half. It does not identify a causal effect of length.

| Task | Method | Shorter half: Δscore | Longer half: Δscore |
|---|---|---:|---:|
| MultiFieldQA-en | SnapKV | +0.00 | -16.02 |
| MultiFieldQA-en | PyramidKV | +0.00 | -11.99 |
| MultiFieldQA-en | Ada-SnapKV | +10.00 | -13.76 |
| MultiFieldQA-en | HeadKV-R2 | +10.00 | -9.32 |
| HotpotQA | SnapKV | +0.00 | +0.00 |
| HotpotQA | PyramidKV | +0.00 | +0.00 |
| HotpotQA | Ada-SnapKV | +0.00 | +0.00 |
| HotpotQA | HeadKV-R2 | +0.00 | +0.00 |
| Qasper | SnapKV | -9.41 | -16.07 |
| Qasper | PyramidKV | -14.55 | -10.88 |
| Qasper | Ada-SnapKV | -10.40 | -16.87 |
| Qasper | HeadKV-R2 | -3.49 | -2.49 |
| MultiNews | SnapKV | -5.52 | -10.81 |
| MultiNews | PyramidKV | -5.82 | -8.80 |
| MultiNews | Ada-SnapKV | -5.60 | -6.68 |
| MultiNews | HeadKV-R2 | -2.30 | -7.63 |
| LCC | SnapKV | -5.20 | -23.80 |
| LCC | PyramidKV | -5.60 | -15.20 |
| LCC | Ada-SnapKV | -5.20 | -22.20 |
| LCC | HeadKV-R2 | -9.00 | -14.20 |

![Length-stratified quality](figures/length_quality.png)

For example, MultiFieldQA-en SnapKV changed from a 0.00-point gap in the shorter half to −16.02 in the longer half; LCC changed from −5.20 to −23.80. The pattern is not universal: PyramidKV's Qasper gap was less negative in the longer half. Each subgroup contains only five inputs.

## Interpretation and next review

The experiment supplies a consistent quality/time/memory comparison and validated evidence-position logs. It does **not** yet establish which automatically scored differences are genuine errors, or why a particular allocation caused them. Inspect the same examples across all five methods, cite the supplied source, and compare the evidence span's retained positions. Record observed facts separately from proposed explanations. No evidence-restoration or allocation-control intervention is part of Experiment A.

Five timing repetitions measure timing variability; they do not turn 10 questions into 50 independent quality samples. R=5 was chosen by a prospective probe rule, not a verified professor requirement. These small, eligibility-filtered samples support descriptive observations, not population rankings, equivalence, significance or broad generalization. Output caps, especially all LCC completions and several Qasper/MultiNews answers, must be considered during review.

## Rebuild these summaries

```bash
python3 experiment_a/build_results.py --run-dir workspace/runs/expA_128_20261125_v1 --output-dir /tmp/experiment-a-analysis
```

The script checks all 250 condition identities and recomputes every median from the 1,250 raw timing rows before making these tables. `analysis_metadata.json` records input and script hashes; `descriptive_summary.csv` and `length_descriptive_summary.csv` contain the plotted aggregates. All original results remain unchanged.
