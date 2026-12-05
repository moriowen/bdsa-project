#!/usr/bin/env python3
"""Generate descriptive Experiment A tables/figures from the audited new run.

No inference, source edits, or previous-result access. Requires matplotlib.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics as st

TASKS = ['multifieldqa_en', 'hotpotqa', 'qasper', 'multi_news', 'lcc']
METHODS = ['FullKV', 'snapkv', 'pyramidkv', 'adakv', 'headkv']
TASK_NAMES = dict(zip(TASKS, ['MultiFieldQA-en', 'HotpotQA', 'Qasper', 'MultiNews', 'LCC']))
METHOD_NAMES = dict(zip(METHODS, ['FullKV', 'SnapKV', 'PyramidKV', 'Ada-SnapKV', 'HeadKV-R2']))
METRICS = ['QA F1', 'QA F1', 'QA F1', 'ROUGE-L', 'Code similarity']
COLORS = ['#252525', '#0072B2', '#E69F00', '#009E73', '#CC79A7']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def matrix_table(rows, value, precision=2, unit=''):
    lines = ['| Task | ' + ' | '.join(METHOD_NAMES[m] for m in METHODS) + ' |',
             '|---|' + '---:|' * len(METHODS)]
    for task in TASKS:
        lines.append('| ' + TASK_NAMES[task] + ' | ' + ' | '.join(
            f'{rows[(task, m)][value]:.{precision}f}{unit}' for m in METHODS) + ' |')
    return '\n'.join(lines)


def build(run, out):
    out.mkdir(parents=True, exist_ok=True)
    figures = out / 'figures'
    figures.mkdir(exist_ok=True)
    audit = json.loads((run / 'audits/audit.json').read_text())
    assert audit['collection_audit_passed'] and audit['repetitions'] == 5
    data = list(csv.DictReader((run / 'tables/all_conditions.csv').open()))
    raw = list(csv.DictReader((run / 'tables/raw_timing.csv').open()))
    assert len(data) == 250 and len(raw) == 1250
    lookup = {(r['id'], r['method']): r for r in data}
    assert len(lookup) == 250
    identities = {r['id'] for r in data}
    assert len(identities) == 50
    for identity in identities:
        matched = [r for r in data if r['id'] == identity]
        assert {r['method'] for r in matched} == set(METHODS)
        assert len({r['input_sha256'] for r in matched}) == 1
    for r in data:
        assert r['reference_valid'] == 'True' and r['primary_latency_eligible'] == 'True'
        assert r['trace_valid'] == 'True' and r['trace_matches_reference'] == 'True'
        timings = [float(t['host_generation_ms']) for t in raw if t['id'] == r['id'] and t['method'] == r['method']]
        assert len(timings) == 5
        assert math.isclose(st.median(timings), float(r['latency_median_ms']), rel_tol=1e-12)
        full = lookup[(r['id'], 'FullKV')]
        assert math.isclose(float(full['latency_median_ms']) / float(r['latency_median_ms']),
                            float(r['speedup_vs_fullkv']), rel_tol=1e-12)
    groups = {(t, m): [r for r in data if r['task'] == t and r['method'] == m] for t in TASKS for m in METHODS}
    assert all(len(g) == 10 for g in groups.values())
    summary = {}
    length_summary = []
    for (task, method), group in groups.items():
        summary[(task, method)] = {
            'task': task, 'method': method, 'n': len(group),
            'quality_mean': st.mean(float(r['score_0_100']) for r in group),
            'generation_latency_median_seconds': st.median(float(r['latency_median_ms']) for r in group) / 1000,
            'generation_latency_mean_seconds': st.mean(float(r['latency_median_ms']) for r in group) / 1000,
            'paired_speedup_median': st.median(float(r['speedup_vs_fullkv']) for r in group),
            'generated_tokens_mean': st.mean(float(r['generated_tokens']) for r in group),
            'prefill_kv_mean_mib': st.mean(float(r['prefill_logical_bytes']) / 2**20 for r in group),
            'peak_allocated_mean_gib': st.mean(float(r['peak_allocated_bytes']) / 2**30 for r in group),
            'output_limit_count': sum(r['reached_output_limit'] == 'True' for r in group),
        }
        for length in ('short', 'long'):
            half = [r for r in group if r['length_group'] == length]
            assert len(half) == 5
            length_summary.append({'task': task, 'method': method, 'length_group': length, 'n': 5,
                'mean_score_difference_vs_fullkv': st.mean(float(r['score_difference_vs_fullkv']) for r in half),
                'median_paired_speedup_vs_fullkv': st.median(float(r['speedup_vs_fullkv']) for r in half),
                'input_token_min': min(int(r['input_tokens']) for r in half),
                'input_token_max': max(int(r['input_tokens']) for r in half)})
    with (out / 'descriptive_summary.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(summary.values())))); w.writeheader(); w.writerows(summary.values())
    with (out / 'length_descriptive_summary.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(length_summary[0])); w.writeheader(); w.writerows(length_summary)

    os.environ.setdefault('MPLCONFIGDIR', str(out / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 180, 'figure.dpi': 110, 'font.family': 'DejaVu Sans'})
    fig, axes = plt.subplots(2, 5, figsize=(19, 8.7), gridspec_kw={'height_ratios': [1, 1]})
    for col, task in enumerate(TASKS):
        ax = axes[0, col]
        vals = [summary[(task, m)]['quality_mean'] for m in METHODS]
        ax.bar(range(5), vals, color=COLORS, width=.72)
        ax.set_title(TASK_NAMES[task], fontweight='bold')
        ax.set_ylim(0, 70)
        for i, v in enumerate(vals): ax.text(i, v + 1, f'{v:.1f}', ha='center', fontsize=10)
        ax.set_xticks(range(5), [METHOD_NAMES[m] for m in METHODS], rotation=45, ha='right')
        ax.set_ylabel(METRICS[col] + ' (0–100)')
        ax.grid(axis='y', alpha=.18); ax.set_axisbelow(True)
        ax = axes[1, col]
        times = [summary[(task, m)]['generation_latency_mean_seconds'] for m in METHODS]
        ax.bar(range(5), times, color=COLORS, width=.72)
        for i, value in enumerate(times):
            ax.text(i, value + max(times)*.025, f'{value:.2f}', ha='center', fontsize=10)
        ax.set_ylim(0, max(times)*1.18)
        ax.set_xticks(range(5), [METHOD_NAMES[m] for m in METHODS], rotation=45, ha='right')
        ax.set_ylabel('Mean generation time (seconds)')
        ax.grid(axis='y', alpha=.18); ax.set_axisbelow(True)
    fig.suptitle('Experiment A: answer quality and measured generation latency', fontsize=18, fontweight='bold')
    fig.text(.5, .015, '10 inputs per task. Quality: arithmetic mean. Time: arithmetic mean of 10 per-input medians; each input has 5 timing runs.\nTask-specific y-axis scales for time. Complete-answer lengths can differ by method. Descriptive results; no confidence or equivalence claim.', ha='center', fontsize=11)
    fig.tight_layout(rect=[0,.08,1,.95]); fig.savefig(figures/'quality_latency.png'); fig.savefig(figures/'quality_latency.pdf'); plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(14,5.7))
    for i,m in enumerate(METHODS):
        axes[0].plot(range(5),[summary[(t,m)]['prefill_kv_mean_mib'] for t in TASKS], marker='o',color=COLORS[i],label=METHOD_NAMES[m])
        axes[1].plot(range(5),[summary[(t,m)]['peak_allocated_mean_gib'] for t in TASKS],marker='o',color=COLORS[i],label=METHOD_NAMES[m])
    axes[0].set_yscale('log');axes[0].set_ylabel('Mean prefill K/V storage\n(MiB; log scale)')
    axes[0].set_title('K/V storage immediately after prefill')
    axes[1].set_ylabel('Mean peak allocated memory\n(GiB; PyTorch tensors)')
    axes[1].set_title('Peak includes model, input and temporary tensors')
    for ax in axes:
        ax.set_xticks(range(5),[TASK_NAMES[t] for t in TASKS],rotation=20,ha='right');ax.grid(axis='y',alpha=.2)
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, ncol=5, loc='upper center', bbox_to_anchor=(.5,.91), fontsize=10)
    fig.suptitle('A small KV cache does not imply a small total GPU allocation',fontsize=17,fontweight='bold')
    fig.text(.5,.02,'Means over 10 inputs per task; trace-disabled reference execution. Compressed curves overlap.\nK/V logical bytes equal unique storage bytes in this run. Peak allocated memory is not device-total VRAM usage.',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.1,1,.82]);fig.savefig(figures/'memory.png');fig.savefig(figures/'memory.pdf');plt.close(fig)

    fig,axes=plt.subplots(1,5,figsize=(18,5.5),sharey=True)
    for col,task in enumerate(TASKS):
        ax=axes[col]
        for k,g in enumerate(('short','long')):
            vals=[next(x['mean_score_difference_vs_fullkv'] for x in length_summary if x['task']==task and x['method']==m and x['length_group']==g) for m in METHODS[1:]]
            ax.bar([i+(k-.5)*.36 for i in range(4)],vals,width=.34,label='Shorter half' if g=='short' else 'Longer half',color=['#56B4E9','#D55E00'][k])
        ax.axhline(0,color='#555555',linewidth=1)
        ax.set_title(TASK_NAMES[task],fontweight='bold')
        ax.set_xticks(range(4),[METHOD_NAMES[m] for m in METHODS[1:]],rotation=45,ha='right')
        ax.set_ylim(-28,14);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    axes[0].set_ylabel('Mean score difference vs FullKV\n(task-specific score points)')
    axes[-1].legend(frameon=False,fontsize=10)
    fig.suptitle('Shorter and longer selected inputs: paired quality differences',fontsize=17,fontweight='bold')
    fig.text(.5,.02,'5 different inputs in each half, defined within each task. These are descriptive strata, not a controlled length experiment.\nTask metrics differ; differences must not be pooled across tasks.',ha='center',fontsize=11)
    fig.tight_layout(rect=[0,.1,1,.92]);fig.savefig(figures/'length_quality.png');fig.savefig(figures/'length_quality.pdf');plt.close(fig)

    length_lines=['| Task | Method | Shorter half: Δscore | Longer half: Δscore |','|---|---|---:|---:|']
    for t in TASKS:
        for m in METHODS[1:]:
            v=[next(x['mean_score_difference_vs_fullkv'] for x in length_summary if x['task']==t and x['method']==m and x['length_group']==g) for g in ('short','long')]
            length_lines.append(f'| {TASK_NAMES[t]} | {METHOD_NAMES[m]} | {v[0]:+.2f} | {v[1]:+.2f} |')
    compressed=[r for r in data if r['method']!='FullKV']
    lo=min(float(r['prefill_logical_bytes'])/2**20 for r in compressed);hi=max(float(r['prefill_logical_bytes'])/2**20 for r in compressed)
    text=f'''# Experiment A — results

Run `expA_128_20261125_v1`, Slurm job **7325778**, completed on November 25, 2026 (America/New_York). Only this new run is summarized. The collection audit passed: **250 reference answers, 250 matching traces, and 1,250 matching timing runs**. Human correctness review is **pending**; no causal mechanism is established.

## What the data show

- **Smaller KV did not guarantee faster answers in this implementation.** The planned task-level mean generation time was higher than FullKV in 18 of 20 compressed-method/task pairs. The exceptions were SnapKV and HeadKV-R2 on MultiFieldQA-en, which also generated fewer tokens on average. This concerns complete-answer generation under this setup, not a universal claim about these algorithms.
- **Quality differences depended on the task.** HotpotQA mean F1 was 55.71 for all methods. On Qasper, FullKV scored 36.54; SnapKV, PyramidKV and Ada-SnapKV scored 22.90–23.83, while HeadKV-R2 scored 33.55. On MultiNews and LCC, every compressed method had a lower mean automatic score than FullKV.
- **Keeping the same average KV budget did not make the outputs equivalent.** On MultiFieldQA-en, HeadKV-R2's mean F1 was 40.45 versus FullKV's 40.12; this small descriptive difference is not evidence of superiority.
- **KV savings and total GPU-memory savings are different quantities.** Compressed prefill K/V was {lo:.4f}–{hi:.4f} MiB. The model and temporary tensors still account for most peak allocated memory.

## Automatic answer quality

Arithmetic mean over 10 inputs per task; all scores are displayed on a 0–100 scale. The first three tasks use QA F1, MultiNews uses ROUGE-L, and LCC uses code edit similarity. These metrics are **not** combined into an overall accuracy. FullKV is a comparator, not ground truth.

{matrix_table(summary,'quality_mean')}

![Quality and latency](figures/quality_latency.png)

## Generation time

For each input and method, the primary time is the **median of five synchronized wall-time measurements**. Following the plan, the primary table below is the **arithmetic mean of those 10 per-input median times**, in seconds. It includes prefill, KV compression and complete answer generation; it excludes loading, tokenization, input transfer, scoring and trace I/O.

{matrix_table(summary,'generation_latency_mean_seconds',3)}

As a secondary description, the following table preserves pairing: first calculate `FullKV time / method time` on each input, then take the median of the 10 ratios. A value above 1× means faster. This differs from a ratio of task-level mean times. All 20 compressed-method/task median paired ratios are below 1×, even though the primary mean time improves for two pairs: means and medians respond differently to large changes on a few inputs.

{matrix_table(summary,'paired_speedup_median',3,'×')}

Answer lengths differ, so total-time differences cannot be attributed to cache computation alone. Mean generated token counts (including stop tokens) were:

{matrix_table(summary,'generated_tokens_mean',1)}

All 50 LCC answers reached the 64-token limit, providing an equal-output-length comparison in this sample; compressed-method paired speedups there were 0.828–0.867×. LCC scoring extracts the official first acceptable code line, while generation timing covers all 64 generated tokens. This is not a functional correctness test.

## K/V storage and GPU allocation

The 16 MiB target applies **immediately after prefill**, not throughout decoding. Every compressed reference/trace passed the ±0.5% logical and unique-storage byte gate. Decode grows the cache. FullKV remains uncompressed.

Mean prefill K/V storage, MiB:

{matrix_table(summary,'prefill_kv_mean_mib',2)}

Mean peak PyTorch allocated memory from trace-disabled reference runs, GiB:

{matrix_table(summary,'peak_allocated_mean_gib',3)}

![K/V and GPU allocation](figures/memory.png)

This peak includes the model, inputs and temporary tensors. It is not total device VRAM usage, and does not include tracing overhead. Reserved allocation and per-input/final-cache values are available in the complete condition table.

## Shorter versus longer selected inputs

Each task has five inputs from each half of its eligible length distribution. These are different questions/documents, so difficulty and content also differ. The table uses a paired difference against FullKV **on the same input** before averaging within each half. It does not identify a causal effect of length.

{chr(10).join(length_lines)}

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
'''
    (out/'RESULTS.md').write_text(text)
    metadata={'run_id':audit['run_id'],'source_data_sha256':{name:digest(run/name) for name in ('tables/all_conditions.csv','tables/raw_timing.csv','audits/audit.json')},'script_sha256':digest(__file__),'matplotlib_version':matplotlib.__version__,'quality_aggregation':'mean over ten inputs per task','time_aggregation':'arithmetic mean over ten per-input medians of five repetitions','speedup_aggregation':'median of ten paired FullKV/method ratios','input_count':50,'condition_count':250,'raw_timings':1250,'human_review_status':'pending','causal_explanation_status':'not_established'}
    (out/'analysis_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({'output':str(out),'conditions':len(data),'timings_verified':len(raw),'figures':3}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args();build(args.run_dir,args.output_dir)
