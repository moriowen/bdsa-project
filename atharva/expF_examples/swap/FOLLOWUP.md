# Follow-up swap and margin jobs (prepared, not yet submitted)

These jobs answer review findings that need a GPU. Submit them from `~/bdsa-expF` on ICE after the
queued jobs 7572387 (HotpotQA 4 MiB) and 7572641 (MultiNews H1 swap) have started, so they do not
compete with them. Every job is one A100, as in the original swap runs, so the identity check can
reproduce the stored answers.

Copy first (from the repository root on the Mac):

```sh
cd atharva/expF_examples/swap
scp swap_runner.py margin_runner.py make_variant_cases.py swap_expF.sbatch \
    cases_*_rescue.json cases_lcc2_var.json cases_qasper2_var.json \
    amohite8@login-ice.pace.gatech.edu:bdsa-expF/expF/swap/
```

## 1. More random controls for the 28 evidence rescues (finding 01)

15 more random swaps (random_6 .. random_20) per rescue pair, appended to new files. 28 pairs x 17 runs
(identity and evidence are rerun as checks). Expected: about 1 to 2 hours per job.

```sh
E='--random-seeds 15 --first-seed 6'
sbatch --export=ALL,SETS="qasper_rescue:expF_qasper_20261202:qasper qasper2_rescue:expF_qasper2_20261203:qasper2",EXTRA="$E",OUT=rescue20 -t 2:00:00 expF/swap/swap_expF.sbatch
sbatch --export=ALL,SETS="lcc_rescue:expF_lcc_20261202:lcc lcc2_rescue:expF_lcc2_20261203:lcc2",EXTRA="$E",OUT=rescue20 -t 2:00:00 expF/swap/swap_expF.sbatch
sbatch --export=ALL,SETS="multinews_rescue:expF_multinews_20261202:multi_news",EXTRA="$E",OUT=rescue20 -t 2:30:00 expF/swap/swap_expF.sbatch
```

Note: OUT is shared by the sets of one job, so each method file holds the cases of both sets.

## 2. Which span and which layers (finding 07)

LCC H2 (far definition vs near call) and Qasper H1 (three dataset lines), for the three failing methods.
Each variant case restores one evidence string, or all evidence in one layer group (0-9, 10-21, 22-31).
33 cases x 7 runs.

```sh
sbatch --export=ALL,SETS="lcc2_var:expF_lcc2_20261203:lcc2 qasper2_var:expF_qasper2_20261203:qasper2" -t 2:00:00 expF/swap/swap_expF.sbatch
```

## 3. Near-tie margins (finding 25, and the "unstable" pairs of Supplement 2)

Log-probability margin at the first token where each failing answer leaves FullKV's answer. One run per
pair, all 46 pairs. Final report M1 (MultiFieldQA) needs the main run's inputs from the private release
(`main_16mib_trace_20261103`), which are not on ICE; the Supplement 2 pairs can run now.

```sh
for S in qasper:expF_qasper_20261202:qasper qasper2:expF_qasper2_20261203:qasper2 lcc:expF_lcc_20261202:lcc \
         lcc2:expF_lcc2_20261203:lcc2 multinews:expF_multinews_20261202:multi_news; do
  sbatch --export=ALL,SETS="$S",RUNNER=margin_runner.py,OUT=margin -t 1:00:00 expF/swap/swap_expF.sbatch
done
```

## After the jobs

```sh
python3 example_level_analysis/four_benchmarks/scripts/swap_sheet.py <bench dir> <fetched jsonl files> > sheet.md
```

The sheet checks the identity condition and lists every condition's answer for hand labelling.
