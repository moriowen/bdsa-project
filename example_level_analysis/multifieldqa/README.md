# Example-level analysis: MultiFieldQA

Nine MultiFieldQA questions (three easy, three medium, three hard), each answered by FullKV, SnapKV, PyramidKV, Ada-SnapKV and HeadKV-R2 at the same 16 MiB compressed-cache budget, with an analysis of why each method did or did not answer correctly.

**Start with [report.md](report.md).** It is self-contained.

## What is in this directory

| File | Content |
|---|---|
| `report.md` | The analysis: setup, mechanisms, all nine examples, synthesis, limits |
| `summary.csv` | One row per example: ID, difficulty, success count, F1 and correctness label for all five methods |
| `selected_examples.json` | Complete question, full original context, all reference answers, evidence and distractor quotes with token ranges, every method's verbatim answer, F1, label and generated token IDs, and the existing intervention outputs where available |
| `selection_manifest.json` | Selection procedure, reasons for each choice, unselected candidates with the reason, and an automatic screen of all 92 questions |
| `traces/<label>_<method>.json.gz` | Retained prompt positions for each of the 256 (layer, KV head) pairs, and per-head capacity, for the 36 compressed runs |
| `traces/retention_metrics.json` | Derived retention numbers used in the report (evidence, distractors, key words, question, per layer and per head, score ranks, slot shares by region) |
| `figures/` | Per example: `<label>_overview.png` (retained positions by layer, plus evidence retention per layer) and `<label>_evidence_tokens.png` (per-token retention around the evidence); `allocation_by_method.png`; `summary_evidence_retention.png` |
| `scripts/` | All selection and analysis code (below) |

## Configuration (reused, not re-run)

All answers and traces come from the completed run `main_16mib_trace_20261103` (ICE job 6788672, one A100 80GB PCIe). No new inference was run for this analysis.

| Item | Value |
|---|---|
| Dataset | LongBench v1 `multifieldqa_en`; the 92 of 150 questions whose prompt fits in 8,128 tokens; no truncation |
| Model | `meta-llama/Meta-Llama-3-8B-Instruct` @ `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`, BF16, FlashAttention 2 |
| Prompt | Official LongBench `multifieldqa_en` prompt, one user message in the Llama-3 chat template, generation prompt added |
| Decoding | Greedy, batch 1, `max_new_tokens=64`, EOS `128001`/`128009` |
| Implementation | KVCache-Factory `94255b6fe5127117f2e7f3b6d7ca7bd155ba9ab0` |
| Common selection settings | Observation window 8, max-pool kernel 7, GQA mean score aggregation, no merging |
| SnapKV | `max_capacity_prompt=128` |
| PyramidKV | `max_capacity_prompt=117`, `beta=20` |
| Ada-SnapKV | `max_capacity_prompt=128`, `floor_ratio=0.2`, `normalize=true` |
| HeadKV-R2 | `max_capacity_prompt=120`, `head_beta=1.01`, Factory retrieval-reasoning head table (sha256 `4d23c9fb…`) |
| Budget | 16,777,216 B ±0.5% of K/V tensors after prefill, measured on the real tensors (allocated storage, not theoretical); FullKV uncompressed |
| Metric | Official LongBench `qa_f1_score`, maximum over references |

These are the same settings as the team's Experiment A. Every method received identical token IDs for each question.

## Method

1. **Correctness rule fixed first** (`scripts/examples_config.json`, `correctness_rule`): correct, partial or incorrect by reading the answer against the reference and the context; only "correct" counts as a success; F1 is reported but is not a threshold.
2. **Screening.** `build_candidates.py` joins each question, its references and the five answers. Every question was read. Questions with five identical answers cannot show a method difference; questions where FullKV is wrong or partial were excluded.
3. **Labelling and difficulty.** The four compressed answers of each remaining candidate were labelled. Difficulty is the number of correct compressed answers: easy 4/4, medium 2–3/4, hard 0–1/4. FullKV does not count, and it is correct on all nine selected examples.
4. **Choice for diversity** (reasons in `selection_manifest.json`): easy examples at different evidence positions and lengths; medium examples with different failing methods plus one 2/2 split; hard examples with one 0/4 example (FullKV correct) and two 1/4 examples won by different methods.
5. **Retention analysis.** `analyze_retention.py` maps each evidence and distractor quote to exact token positions (byte-level BPE alignment) and measures, per method, which of the 256 layer-heads keep them, by layer and by head, plus the shared selection-score rank.
6. **Interventions.** Where the earlier Experiment 4 (evidence swap, same run settings) covered a selected question (M1, M2, M3, H1), its outputs are included and used for causal statements. Nothing else in the report is presented as causal.

## Reproduce

Inputs needed: this repository, plus the four method trace archives of the private release `experiment-main_16mib_trace_20261103` (repository `Kawaislands/bdsa-project`).

```bash
# 1. Trace archives (about 1 GB; the sha256 values are in old/main/results/main_16mib_trace_20261103/RELEASE_ASSETS.json)
mkdir -p /tmp/ela_assets && cd /tmp/ela_assets
gh release download experiment-main_16mib_trace_20261103 --repo Kawaislands/bdsa-project \
  --pattern '*-main-snapkv-traces.tar.gz' --pattern '*-main-pyramidkv-traces.tar.gz' \
  --pattern '*-main-adakv-traces.tar.gz' --pattern '*-main-headkv-traces.tar.gz'
for f in *-traces.tar.gz; do tar -xzf "$f"; done

# 2. Analysis (from this directory; Python 3 with numpy and matplotlib)
cd <repo>/example_level_analysis/multifieldqa
python3 -I scripts/build_candidates.py /tmp/ela_candidates.json      # all 92 questions with five answers (screening table)
python3 -I scripts/analyze_retention.py /tmp/ela_assets/runs/main_16mib_trace_20261103/main/traces .
python3 -I scripts/plot_allocation.py . M3
python3 -I scripts/select_examples.py .
```

`select_examples.py` checks that each example's label count matches its difficulty and that FullKV is correct. `analyze_retention.py` checks that every quote occurs exactly once in the prompt and that each trace matches the input length.

## Extending to the other four datasets

The scripts are dataset-agnostic except for three paths:

- `DATA` and `RUN` in `build_candidates.py` and `select_examples.py`
- `MAPS` in `analyze_retention.py`

For HotpotQA, Qasper, MultiNews and LCC, the comparable source is Experiment A (`experiment_a/`, same settings, 10 inputs per task with traces). Ten inputs may be too few for all required patterns. If so, new inputs must be run through the same frozen runner (`workspace/experiment_a`) at the same budget. Then write a new `examples_config.json` (correctness rule, labels, evidence quotes) for each dataset. For MultiNews (ROUGE) and LCC (edit similarity), the correctness rule needs a task-specific definition, because "the answer" is a summary or a line of code.

## Previous work

Nothing outside this directory was changed. The run, traces, Experiment 4 and all earlier analyses remain where they were.
