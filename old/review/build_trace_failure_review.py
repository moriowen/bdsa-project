#!/usr/bin/env python3
"""Build source-grounded candidate review from immutable saved artifacts only."""
import argparse
import json
from pathlib import Path
from trace_retention_metrics import (METHODS, capacity_summary, derive_mapping,
    measure_quote, prepare_trace, read_json, sha256)

EXPERIMENT = 'main_16mib_trace_20261103'
NAMES = {'FullKV':'FullKV','snapkv':'SnapKV','pyramidkv':'PyramidKV',
         'adakv':'AdaKV (Factory Ada-SnapKV)','headkv':'HeadKV (Factory HeadKV-R2)'}


def dump(path, obj, compact=False):
    path.write_text(json.dumps(obj,ensure_ascii=False,
        indent=None if compact else 2,separators=(',',':') if compact else None)+'\n',encoding='utf-8')


def pct(value):
    return f'{100*value:.1f}%'


def build(run, dataset_path, spec_path, out):
    assert run.name == EXPERIMENT
    out.mkdir(parents=True,exist_ok=True)
    (out/'contexts').mkdir(exist_ok=True)
    data={x['_id']:x for x in map(json.loads,dataset_path.read_text().splitlines())}
    comparison=read_json(run/'main/scoring/comparison.json')
    questions={x['evaluation_order']:x for x in comparison['questions']}
    rows={m:{x['id']:x for x in map(json.loads,(run/'main'/f'{m}.jsonl').read_text().splitlines())} for m in METHODS}
    specs=read_json(spec_path)
    assert set(specs)==set(METHODS[1:]) and all(len(x)==5 for x in specs.values())
    checks=[]
    for path in sorted((run/'input_maps').glob('*.json.gz')):
        mapping=derive_mapping(read_json(path))
        assert mapping['context']==data[mapping['question_id']]['context']
        assert mapping['question']==data[mapping['question_id']]['input']
        checks.append(dict(question_id=mapping['question_id'],evaluation_order=mapping['evaluation_order'],
            input_map_sha256=sha256(path),**mapping['derived_alignment']))
    assert len(checks)==92
    dump(out/'alignment_validation.json',dict(experiment_id=EXPERIMENT,status='passed',map_count=len(checks),
        total_tokens=sum(x['token_count'] for x in checks),
        original_zero_width_tokens=sum(x['original_zero_width_tokens'] for x in checks),
        changed_character_spans=sum(x['changed_character_spans'] for x in checks),checks=checks))
    cache={}
    result=[]
    for method in METHODS[1:]:
        assert len({s['evaluation_order'] for s in specs[method]})==5
        for spec in specs[method]:
            order=spec['evaluation_order'];q=questions[order];qid=q['id']
            if qid not in cache:
                map_path=run/'input_maps'/f'{qid}.json.gz'
                mapping=derive_mapping(read_json(map_path))
                traces={m:read_json(run/'main'/'traces'/m/m/f'{qid}.json.gz') for m in METHODS}
                heads={m:prepare_trace(t) for m,t in traces.items()}
                for m,t in traces.items():
                    path=run/'main'/'traces'/m/m/f'{qid}.json.gz'
                    assert sha256(path)==rows[m][qid]['retained_position_trace']['sha256']
                    assert rows[m][qid]['input_token_ids_sha256']==mapping['input_token_ids_sha256']
                    assert len(heads[m])==256
                    assert all(h['capacity']==len(h['positions']) for h in heads[m])
                cache[qid]=(mapping,traces,heads)
                (out/'contexts'/f'question_{order:03d}.txt').write_text(data[qid]['context'],encoding='utf-8')
            mapping,traces,heads=cache[qid]
            evidence=[]
            for e in spec['evidence']:
                measurements={m:measure_quote(mapping,heads[m],e['quote']) for m in METHODS}
                assert measurements['FullKV']['aggregate']['token_retention_fraction']==1
                assert measurements['FullKV']['aggregate']['union_token_coverage']==1
                evidence.append(dict(**e,methods=measurements))
            absence=[dict(text=t,case_insensitive_occurrences=data[qid]['context'].lower().count(t.lower())) for t in spec.get('absence_checks',[])]
            # Reports of absence must be independently true in the supplied source.
            assert all(x['case_insensitive_occurrences']==0 for x in absence)
            answers={m:dict(prediction=rows[m][qid]['prediction'],qa_f1=q['methods'][m]['qa_f1'],
                        generated_token_count=rows[m][qid]['generated_token_count'],
                        termination_reason=rows[m][qid]['termination_reason']) for m in METHODS}
            result.append(dict(case_id=f'{method}-{order:03d}',method=method,evaluation_order=order,
                question_id=qid,question=data[qid]['input'],references=data[qid]['answers'],
                source_context_path=f'contexts/question_{order:03d}.txt',
                source_context_sha256=sha256(out/'contexts'/f'question_{order:03d}.txt'),
                input_map_path=f'input_maps/{qid}.json.gz',input_map_sha256=sha256(run/'input_maps'/f'{qid}.json.gz'),
                input_token_ids_sha256=mapping['input_token_ids_sha256'],derived_alignment=mapping['derived_alignment'],
                assessment=spec,answers=answers,evidence=evidence,absence_checks=absence,
                capacity={m:capacity_summary(traces[m]) for m in METHODS},
                trace_provenance={m:dict(path=f'main/traces/{m}/{m}/{qid}.json.gz',
                    sha256=rows[m][qid]['retained_position_trace']['sha256']) for m in METHODS},
                human_review_status='pending',causal_status='unverified'))
    metrics=dict(schema_version=1,experiment_id=EXPERIMENT,
        source_scoring_sha256=sha256(run/'main/scoring/comparison.json'),dataset_sha256=sha256(dataset_path),
        selection_spec_sha256=sha256(spec_path),builder_sha256=sha256(Path(__file__)),
        metrics_code_sha256=sha256(Path(__file__).with_name('trace_retention_metrics.py')),
        case_count=len(result),distinct_questions=len(cache),cases=result)
    dump(out/'case_metrics.json',metrics,compact=True)
    queue=[]
    for case in result:
        queue.append(dict(case_id=case['case_id'],method=case['method'],evaluation_order=case['evaluation_order'],
            question_id=case['question_id'],ai_candidate_label=case['assessment']['verdict_candidate'],
            human_review=dict(reviewer=None,reviewed_at=None,fullkv_label=None,method_label=None,
                case_accepted=None,evidence_and_reason=None,causal_status='unverified')))
    dump(out/'review_queue.json',dict(experiment_id=EXPERIMENT,status='human_review_pending',cases=queue))
    for method in METHODS[1:]:
        cases=[c for c in result if c['method']==method]
        lines=[f'# {NAMES[method]}: five failure candidates','',
            f'Experiment `{EXPERIMENT}`. **AI-selected candidates; human labels and causal explanations remain unverified.**',
            '', '[Index and measurement definitions](README.md) · [Alignment correction](ALIGNMENT_CORRECTION.md) · [Machine-readable measurements](case_metrics.json)', '',
            'Each # is the new run’s `evaluation_order`, not a dataset row or an old pilot number. FullKV is assessed separately. All measurements below use the derived, byte-verified source mapping.', '']
        for c in cases:
            s=c['assessment'];order=c['evaluation_order'];m=c['method']
            lines += [f'## #{order} — {s["title"]}', '',f'**Candidate:** {s["verdict_candidate"]}',
                '',f'**Question:** {c["question"]}', '',f'ID: `{c["question_id"]}` · [complete supplied context]({c["source_context_path"]})',
                '', '**Reference answer(s), not an infallible gold judgment:**', '', '```text', '\n'.join(c['references']), '```', '',
                '**FullKV assessment:** '+s['fullkv_assessment'], '', '**Observed answer difference:** '+s['answer_difference'], '',
                '| Method | Official F1 (0–1) | Tokens | Stop |','|---|---:|---:|---|']
            for other,a in c['answers'].items():
                lines.append(f'| {NAMES[other]} | {a["qa_f1"]:.4f} | {a["generated_token_count"]} | {a["termination_reason"]} |')
            for other,a in c['answers'].items():
                lines += ['',f'**{NAMES[other]} exact output:**','', '```text', a['prediction'], '```']
            lines += ['', '### Source evidence and actual retention', '',
                'Retention is the fraction of mapped evidence tokens retained across 32 layers × 8 KV heads. “All tokens” counts pairs retaining the entire quoted span (or all literal occurrences combined); it is not a requirement for understanding. “Union” asks whether each token remains anywhere.', '',
                '| Evidence | Occurrences | Tokens | Retention | All tokens / 256 pairs | Union | L0–7 / L8–15 / L16–23 / L24–31 |',
                '|---|---:|---:|---:|---:|---:|---|']
            for i,e in enumerate(c['evidence'],1):
                metric=e['methods'][m];a=metric['aggregate']
                bands=' / '.join(pct(x['token_retention_fraction']) for x in a['layer_bands'])
                lines.append(f'| E{i}: {e["label"]} | {len(metric["context_char_spans"])} | {a["token_count"]} | {pct(a["token_retention_fraction"])} | {a["all_tokens_pairs"]} | {pct(a["union_token_coverage"])} | {bands} |')
            for i,e in enumerate(c['evidence'],1):
                metric=e['methods'][m]
                spans=', '.join(f'[{a}, {b})' for a,b in metric['context_char_spans'])
                lines += ['',f'**E{i} — {e["label"]}** ({e["role"]}; context character spans {spans})', '', '```text',e['quote'],'```']
                if len(metric['occurrences']) == 1:
                    positions=metric['occurrences'][0]['original_input_positions']
                    pos_text=', '.join(map(str,positions)) if len(positions)<=16 else f'{positions[0]}–{positions[-1]} ({len(positions)} tokens)'
                    lines += ['', f'Original input token positions: {pos_text}.']
                if len(metric['occurrences']) > 1:
                    lines += ['', '| Occurrence context span | Original input token positions | Retention | Entire occurrence / 256 pairs | Union |', '|---|---|---:|---:|---:|']
                    for occurrence in metric['occurrences']:
                        a,b=occurrence['context_char_span'];positions=occurrence['original_input_positions'];stats=occurrence['metrics']
                        pos_text=', '.join(map(str,positions)) if len(positions)<=16 else f'{positions[0]}–{positions[-1]} ({len(positions)} tokens)'
                        lines.append(f'| [{a}, {b}) | {pos_text} | {pct(stats["token_retention_fraction"])} | {stats["all_tokens_pairs"]} | {pct(stats["union_token_coverage"])} |')
            if c['absence_checks']:
                lines += ['', '**Whole-context absence check (case-insensitive literal search):** '+', '.join(f'`{a["text"]}`: {a["case_insensitive_occurrences"]}' for a in c['absence_checks'])+'. This does not search external documents.']
            lines += ['', '**Same evidence, all methods:**', '', '| Evidence | FullKV | SnapKV | PyramidKV | AdaKV | HeadKV |','|---|---:|---:|---:|---:|---:|']
            for i,e in enumerate(c['evidence'],1):
                lines.append('| E'+str(i)+' | '+' | '.join(pct(e['methods'][other]['aggregate']['token_retention_fraction']) for other in METHODS)+' |')
            cap=c['capacity'][m]
            lines += ['',f'**Actual capacity:** {cap["min"]}–{cap["max"]} retained input tokens per layer/head, including the 8-token recent window; {cap["total"]:,} head-token slots in total. Allocation mode: `'+', '.join(cap['allocation_modes'])+'`.',
                '', '**Selection-score check:** Counts below/equal/above the lowest selected historical score, compared separately within each head. Equal scores include ties and cannot predict selection by themselves; these scores are not causal influence measures.', '',
                '| Evidence | Below | Equal | Above | Compared token/head pairs |', '|---|---:|---:|---:|---:|']
            for i,e in enumerate(c['evidence'],1):
                a=e['methods'][m]['aggregate']['within_head_historical_score_vs_selected_min']
                lines.append(f'| E{i} | {a["below"]} | {a["equal"]} | {a["above"]} | {a["comparisons"]} |')
            lines += ['', '**Cause hypothesis, not a finding:** '+s['hypothesis'], '', '**Other explanations to retain:**','']
            lines += ['- '+x for x in s['alternative_explanations']]
            lines += ['', '### Teammate checks', '']+ [f'{i}. {x}' for i,x in enumerate(s['human_checks'],1)]
            lines += ['', '**Proposed causal test (not performed):** '+s['proposed_test'], '',
                f'**Provenance:** input-map SHA-256 `{c["input_map_sha256"]}`; {NAMES[m]} trace SHA-256 `{c["trace_provenance"][m]["sha256"]}`. Per-token counts, all per-layer/head capacities, all occurrences, and allocation records are in `case_metrics.json` under `{c["case_id"]}`.', '']
        (out/f'{method}.md').write_text('\n'.join(lines).rstrip()+'\n',encoding='utf-8')
    print(json.dumps(dict(case_count=len(result),distinct_questions=len(cache),alignment_maps=len(checks),
        output=str(out),metrics_bytes=(out/'case_metrics.json').stat().st_size)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--selections',type=Path,default=Path(__file__).parent/'trace_failure_candidates/selected_cases.json')
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).parent/'trace_failure_candidates')
    args=parser.parse_args()
    build(args.run_dir,args.dataset,args.selections,args.output_dir)
