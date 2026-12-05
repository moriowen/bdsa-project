#!/usr/bin/env python3
"""Create reviewable source/answer comparisons from this new run without judgments."""
import argparse
import csv
import json
from pathlib import Path
import re

METHODS = ('FullKV', 'snapkv', 'pyramidkv', 'adakv', 'headkv')


def block(text):
    fence = '`' * max(3, 1 + max((len(m.group()) for m in re.finditer(r'`+', text)), default=0))
    return fence + '\n' + text + '\n' + fence + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    inputs = [json.loads(line) for line in (args.run_dir / 'inputs.jsonl').read_text().splitlines()]
    conditions = list(csv.DictReader((args.run_dir / 'tables/all_conditions.csv').open()))
    lookup = {(r['id'], r['method']): r for r in conditions}
    args.out.mkdir(parents=True, exist_ok=True)
    index = ['# All 50 input comparisons\n', 'These pages show the exact supplied context and all five new answers. **Human review is pending**; scores are automatic and FullKV is not ground truth. Case numbers are the new run’s evaluation order, not historical question numbers.\n', '| Case | Task | Length group | Input tokens |', '|---|---|---|---:|']
    for row in inputs:
        number = row['evaluation_order']
        name = f'{number:02d}_{row["task"]}.md'
        index.append(f'| [{number:02d}]({name}) | {row["task"]} | {row["length_group"]} | {row["input_token_count"]} |')
        lines = [f'# Case {number:02d}: {row["task"]}\n', f'ID: `{row["id"]}`. Group: **{row["length_group"]}**. Final input: **{row["input_token_count"]} tokens**. Output cap: **{row["max_new_tokens"]}**.\n', '**Human status: pending.** [Review guide](../REVIEW_GUIDE.md) · [All cases](README.md)\n', '## Question / task input\n', block(row.get('input') or '(No separate question; use the task instruction in the formatted prompt.)'), '## Reference answers\n', block(json.dumps(row['answers'], ensure_ascii=False, indent=2)), '## Automatic measurements\n', 'Time is the median of five full-generation measurements. Score scale: 0–100.\n', '| Method | Score | Time (s) | Output tokens | End reason | Prefill KV (MiB) |', '|---|---:|---:|---:|---|---:|']
        for method in METHODS:
            c = lookup[(row['id'], method)]
            lines.append(f'| {method} | {float(c["score_0_100"]):.2f} | {float(c["latency_median_ms"])/1000:.3f} | {c["generated_tokens"]} | {c["termination_reason"]} | {float(c["prefill_storage_bytes"])/2**20:.4f} |')
        lines += ['\n## All generated answers\n']
        for method in METHODS:
            lines += ['### ' + method + '\n', block(lookup[(row['id'], method)]['prediction'])]
        lines += ['## Original supplied context\n', '<details>\n<summary>Expand the complete untruncated context</summary>\n', block(row['context']), '</details>\n', '## Exact formatted model input\n', '<details>\n<summary>Expand the prompt, including instructions and special tokens</summary>\n', block(row['formatted_prompt']), '</details>\n', '## Position-log lookup\n', 'After [downloading the full run](../REPRODUCE.md), use:\n', f'- Input map: `input_maps/{row["id"]}.json.gz`\n- Per-method trace: `traces/<method>/{row["id"]}.json.gz`\n- Reference record: `records/reference/<method>/rep_00/{row["id"]}.json`\n', 'Locate a source evidence span first, map it to input positions, then inspect each layer/KV-head retention. A kept position alone does not establish use or causation. Record source-based judgments in `data/review_template.csv`.\n']
        (args.out / name).write_text('\n'.join(lines))
    (args.out / 'README.md').write_text('\n'.join(index) + '\n')


if __name__ == '__main__':
    main()
