# Atharva — slide numbers to get

Deck: https://claude.ai/artifact/9AQWpKfgrt9G8YenrzZ6L7 (cover + 5 slides).
Amber codes on the slides map to the items below. Speaker notes on each slide hold the full key.

Compute: ICE only (free course cluster). Nothing paid. Scratch is 98% full: weights go to node-local disk in each job; outputs go to `~/bdsa-runs/` (home, ~3.8 GB free).

Legend: `[ ]` open · `[~]` in progress · `[x]` done · **GPU** needs an ICE job.

## A. No-GPU checks (local)

- [x] **A1 · V1** — last 8 prompt tokens that vote (slide 3). Tokenize case 25 with the pinned Llama-3 tokenizer.
- [x] **A2 · R1–R4** — share of the evidence-sentence tokens kept per method, case 25 (slide 3). From the Experiment A trace in the private bundle.
- [x] **A3 · 34,098** — recount generated answers of Exp 2, 3, 4, 6, 7, 8, 9 from the run files (slides 1, 5).
- [x] **A4 · N0** — Exp 10 answer count and main result (slide 5). Pull from `~/bdsa-runs/exp10_followup_20261117T1725Z` on ICE.
- [x] **A5 · †** — verify each paper's experiments column (slide 1): datasets, models, budgets, baselines; question position or context reuse tested?
- [x] **A6 · D1** — difficulty labels for the 50 inputs, fixed before any new run (slide 2). Qasper answer type, HotpotQA bridge/comparison (join original datasets by question), MultiNews number of source articles, MultiFieldQA and LCC rule set in advance.
- [x] **A7 · L1** — choose one long-input case for the backup slide (largest spread across methods in the long half).
- [x] **A8** — novelty search beyond MiKV and Twilight for a per-input delete-or-demote check (slide 4).

## B. Budget sweep on the common 50 inputs — **GPU**

- [x] **B0** — set up: Experiment A workspace on ICE, new run ID, budgets 4 MiB (32 positions/head) and 64 MiB (512), same input hashes, no timing repeats.
- [x] **B1 · B01–B40** — 50 inputs × 4 methods × 2 budgets = 400 answers (slide 2 heatmap).
- [x] **B2 · S1–S10** — short vs long gap at 4 MiB (from B1 + Experiment A length groups).
- [x] **B3 · E1–E10** — easy vs hard gap at 4 MiB (from B1 + A6).
- [x] **B4 · K-free** — update slide 2 title once B1 is in.

## C. Evidence swap with human evidence — **GPU**

- [x] **C0** — join Qasper evidence paragraphs and HotpotQA supporting facts to the LongBench inputs; map to token positions.
- [-] **C1 · X1–X4** — swap at 4 MiB on Qasper and HotpotQA failures, 5 random controls each (slide 3). Needs B1 to find the failures.

## D. Phase III — **GPU**

- [x] **D0** — fix before any run: threshold τ, 16-bit / 2-bit split (F1), group size 128.
- [x] **D1** — implement coverage check + simulated 2-bit demote in the pinned Factory SnapKV path; unit-test byte count = 16 MiB ±0.5%.
- [x] **D2 · P01–P05, D01–D05** — ours at 16 MiB on the 50 inputs (slide 4).
- [x] **D3 · A1–A3** — ablation: always delete / always demote / gated.
- [x] **D4 · T1** — extra time per answer vs SnapKV.

## E. Optional

- [-] **E1 · N3** — question arrives after prefill, 3 QA tasks (slide 5 row only).

## Log

- 2026-11-29 A1: last 8 tokens = "?\n\n" "Answer" ":" + 5 chat-template tokens; no question word. On slide 3.
- 2026-11-29 A2: evidence sentence kept per head (mean over 256): SnapKV 14.8%, PyramidKV 12.3%, Ada 17.2%, HeadKV 23.2%. `analysis/case_retention.py`. On slide 3.
- 2026-11-29 A4: Exp 10 scored (`exp10_results/analysis`): new-fact follow-ups SnapKV 24–34%, PyramidKV 28–32%, Ada 30–38%, HeadKV 48–58%, FullKV 92–98%; 2,750 answers. Slides 1 and 5 now say 36,848.
- 2026-11-29 A6: labels fixed before results in `analysis/difficulty_labels.json` (rules in `difficulty_labels.py`). Easy/hard: MFQA 4/6, HotpotQA 4/6, Qasper 2/8, MultiNews 3/7, LCC none. Qasper + HotpotQA human evidence saved (for C0).
- 2026-11-29 B0: `expB_budget/` — capacities solved (`capacity_report.json`): 4 MiB Snap 32, Pyramid 20 (layer schedule collapses to uniform), Ada 32 (design total −2.5%, 2% gate), HeadKV 24; 64 MiB Snap 512, Pyramid 514, Ada 512, HeadKV 506 (upper-bound gate; short inputs 83–100% of budget). Worker patch: per-method gate + A100 list. Validate-only passed for all 8. Staged to ICE `~/bdsa-expB`.
- 2026-11-29 B1: job 7410457 (array 0 = 4 MiB + traces, 1 = 64 MiB) submitted, pending.
- 2026-11-29 D0: fixed before runs: tau 0.90 (layer coverage), F 0.50 at 16 bits, KIVI-style 2-bit (keys per channel, values per token, FP16 scale/zero). 16 MiB: 8 window + 60 full + 444 demoted per head = 15.996 MiB equivalent.
- 2026-11-29 D1/D2/D3: `phase3/covkv_runner.py` (monkeypatch of Factory SnapKV kv-head path; modes delete/demote/gated). Job 7410509 submitted. Check: delete mode must reproduce Exp A SnapKV tokens. Demote is simulated (dequantized BF16): quality only, no kernel speed.
- 2026-11-29 A7: long case = Exp A case 28 (Qasper, 5,631 tokens): FullKV 40, Snap 11, Pyramid 38, Ada 11, HeadKV 59. On slide 3 footer.
- 2026-11-29 A5: papers checked. SnapKV §4.2.2 already tests instruction before/after context (hit rate only, not accuracy). Ada-KV v5 already reports question-agnostic compression. None restores evicted tokens or sweeps fact count at fixed budget. Slide 1 updated; † removed.
- 2026-11-29 Prepared `analysis/slide_numbers.py` (B/S/E/K codes) and `phase3/score_phase3.py` (P/D/A/T codes + delete-vs-ExpA token check). Local scorer venv reproduces case 25 F1 = 80.
- 2026-11-29 A8: eviction + low-bit hybrids exist: MiKV 2402.18096, ARKV 2603.08727, RDKV 2605.08317, QEvict 2608.05326. Slide 4 card now says "Builds on"; our claim = one coverage check per layer, tested vs the four on the common set.

- 2026-11-29: ICE login works. Pinned venv `~/bdsa-venv` and wheels present.
- 2026-11-29 B1–B4: job 7410457 done (23 + 16 min). 400/400 ok. Scored → `expB_results/scored_{4mib,64mib}`, `analysis/slide_numbers.json`. PyramidKV 4 MiB = SnapKV on 50/50 (Factory step (24−0)//32 = 0). Slide 2 filled; title now "Quality drops fast below 16 MiB, and 64 MiB still does not close every gap". 4 MiB traces stay on ICE (`~/bdsa-expB/.../4mib/traces`, 430 MB) for C1.
- 2026-11-29 D2–D4: job 7410509 done (8.5 min). 150/150 ok. delete = Exp A SnapKV 50/50. Ours − best of four: MF −5.7, HQ 0, QS −2.2, MN +1.3, LCC +4.5. Ablation mean gap: delete −8.7, demote −4.6, gated −4.0. T1 +0.004 s (simulated). → `phase3_results/score.json`. Slides 4 and 5 filled.
- 2026-11-29 A3: recounted from run files (status ok): Exp 2 2,850; Exp 3 7,800 + 3,900 = 11,700; Exp 4 140; Exp 7 13,300; Exp 8 3,900; Exp 6/9 job 4,416 = 1,104 (StreamingLLM, H2O) + 1,104 (Ada uniform, HeadKV shuffled) + 2,208 same-job references (FullKV, SnapKV, Ada, HeadKV × 6 budgets × 92). All recorded counts confirmed. Deck keeps 37,398 (new arms only); with the references the files hold 39,606.
- 2026-11-29 C0/C1: `expC_swap/prepare_cases.py` → `cases.json`: 23 cases (4 MiB score < FullKV), Qasper 20, HotpotQA 3. HotpotQA evidence mapped by title + best-Jaccard sentence (≥ 0.3), because LongBench passages are not the original paragraphs. 3 Qasper inputs have no usable evidence (unanswerable / table only). Job 7415812 (`expC_swap/swap_runner.py`, 23 × 7 = 161 answers).
- 2026-11-29 E1: `expE_qlater/` — split at the last "Question:" (suffix 14–37 tokens), prefill compresses without the question, then the suffix is fed token by token (Exp 10 stepping). 30 inputs × 5 (FullKV control + 4) = 150 answers, 16 MiB. Job 7415827.
- 2026-11-29 22:05: C1 and E1 dropped for the talk. Jobs 7417941 (swap) and 7415827 (question-later) cancelled while pending; the first swap attempt (7415812) ran on H100 and Ada/HeadKV failed (no sm_90 flash-attn kernels), output kept on ICE in ~/bdsa-runs/failed_h100/. Code stays in expC_swap/ and expE_qlater/.
