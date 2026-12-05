"""Read-only, standard-library measurements of literal source evidence retention.

Positions index the exact formatted model input. Character spans are half-open
Unicode codepoint offsets in the original context, derived from saved ByteLevel pieces after byte-exact prompt reconstruction.
No model, tokenizer, or inference package is imported.
"""
import bisect
import copy
import gzip
import hashlib
import json
from pathlib import Path

METHODS = ['FullKV', 'snapkv', 'pyramidkv', 'adakv', 'headkv']


def read_json(path):
    path = Path(path)
    with (gzip.open(path, 'rt', encoding='utf-8') if path.suffix == '.gz'
          else path.open(encoding='utf-8')) as stream:
        return json.load(stream)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def derive_mapping(original):
    """Repair source alignment without editing original evidence or token IDs.

    The frozen map contains zero-width offsets for many nonempty tokens. Decode
    its recorded ByteLevel token pieces, prove concatenation equals the complete
    formatted prompt bytes, then map cumulative byte spans to Unicode characters.
    Tokens splitting a UTF-8 character intentionally overlap that character.
    """
    mapping = copy.deepcopy(original)
    alphabet = list(range(33,127)) + list(range(161,173)) + list(range(174,256))
    codes = alphabet[:]
    for byte in range(256):
        if byte not in alphabet:
            alphabet.append(byte)
            codes.append(256 + sum(c >= 256 for c in codes))
    inverse = {chr(code):byte for byte,code in zip(alphabet,codes)}
    parts = []
    for token in mapping['tokens']:
        piece = token['token_piece']
        part = (piece.encode('utf-8') if piece.startswith('<|') and piece.endswith('|>')
                else bytes(inverse[c] for c in piece))
        assert part, 'Empty token byte payload'
        parts.append(part)
    prompt = mapping['formatted_prompt']
    payload = prompt.encode('utf-8')
    assert b''.join(parts) == payload, 'ByteLevel pieces do not reconstruct exact prompt'
    boundaries = [0]
    for char in prompt:
        boundaries.append(boundaries[-1]+len(char.encode('utf-8')))
    for span in mapping['formatted_source_spans']:
        field_text = mapping['context'] if span['field']=='context' else mapping['question']
        assert prompt[span['start']:span['end']] == field_text
    offset = changed = zero_width = 0
    for index,(token,part) in enumerate(zip(mapping['tokens'],parts)):
        assert token['position'] == index
        start = bisect.bisect_right(boundaries,offset)-1
        end = bisect.bisect_left(boundaries,offset+len(part))
        old_start,old_end = token['formatted_char_span']
        zero_width += old_start == old_end
        changed += [start,end] != [old_start,old_end]
        token['formatted_char_span'] = [start,end]
        token['formatted_byte_span'] = [offset,offset+len(part)]
        token['text'] = prompt[start:end]
        token['source_spans'] = []
        for source in mapping['formatted_source_spans']:
            a,b=max(start,source['start']),min(end,source['end'])
            if a < b:
                token['source_spans'].append(dict(field=source['field'],
                    char_span=[a-source['start'],b-source['start']]))
        offset += len(part)
    mapping['derived_alignment'] = dict(method='saved_ByteLevel_pieces_exact_prompt_bytes',
        prompt_bytes_sha256=hashlib.sha256(payload).hexdigest(),
        exact_prompt_bytes_match=True,token_count=len(parts),
        original_zero_width_tokens=zero_width,changed_character_spans=changed,
        source_fields_match=True,original_input_token_ids_sha256=mapping['input_token_ids_sha256'])
    return mapping


def occurrences(context, quote):
    if not quote:
        raise ValueError('Empty evidence quote')
    result, start = [], 0
    while True:
        start = context.find(quote, start)
        if start < 0:
            break
        result.append([start, start + len(quote)])
        start += 1
    if not result:
        raise ValueError(f'Evidence is not an exact context substring: {quote!r}')
    return result


def source_positions(mapping, spans):
    positions = []
    for token in mapping['tokens']:
        if any(s['field'] == 'context' and any(
                s['char_span'][0] < end and s['char_span'][1] > start
                for start, end in spans) for s in token['source_spans']):
            positions.append(token['position'])
    if not positions:
        raise ValueError('No mapped tokens overlap the evidence')
    return positions


def prepare_trace(trace):
    """Cache head sets and sorted scores once, independently of evidence choice."""
    heads = []
    for layer in trace['layers']:
        for head in layer['heads']:
            positions = (range(*head['retained_prompt_range']) if 'retained_prompt_range' in head
                         else head['retained_prompt_positions'])
            scores = head.get('candidate_scores', [])
            selected_scores = head.get('selected_historical_scores', [])
            heads.append(dict(layer=layer['layer_index'], head=head['kv_head'],
                              positions=set(positions), capacity=head['prefill_capacity'],
                              scores=scores, sorted_scores=sorted(scores),
                              cutoff=min(selected_scores) if selected_scores else None))
    assert len(heads) == 256
    return heads


def measure_positions(positions, heads):
    target = set(positions)
    counts = [len(target & h['positions']) for h in heads]
    token_counts = [sum(p in h['positions'] for h in heads) for p in positions]
    layers = []
    for layer in range(32):
        group = heads[layer * 8:(layer + 1) * 8]
        hits = counts[layer * 8:(layer + 1) * 8]
        layers.append(dict(layer=layer, capacities=[h['capacity'] for h in group],
                           retained_evidence_tokens_by_head=hits,
                           token_retention_fraction=sum(hits)/(8*len(target)),
                           all_tokens_heads=sum(n == len(target) for n in hits)))
    # Score comparisons only concern historical candidate positions, separately
    # within each head. Equality is kept distinct because top-k ties can be dropped.
    score_counts = dict(below=0, equal=0, above=0, comparisons=0)
    for h in heads:
        if h['cutoff'] is None:
            continue
        for p in positions:
            if p < len(h['scores']):
                value = h['scores'][p]
                relation = 'below' if value < h['cutoff'] else ('equal' if value == h['cutoff'] else 'above')
                score_counts[relation] += 1
                score_counts['comparisons'] += 1
    return dict(token_count=len(target), head_layer_pairs=len(heads),
                token_retention_fraction=sum(counts)/(len(heads)*len(target)),
                any_tokens_pairs=sum(n > 0 for n in counts),
                all_tokens_pairs=sum(n == len(target) for n in counts),
                union_token_coverage=sum(n > 0 for n in token_counts)/len(target),
                tokens=[dict(position=p, retained_in_pairs=n) for p, n in zip(positions, token_counts)],
                layers=layers,
                layer_bands=[dict(layers=[start,start+7], token_retention_fraction=
                    sum(counts[start*8:(start+8)*8])/(64*len(target))) for start in [0,8,16,24]],
                within_head_historical_score_vs_selected_min=score_counts)


def measure_quote(mapping, heads, quote):
    spans = occurrences(mapping['context'], quote)
    combined = source_positions(mapping, spans)
    return dict(quote=quote, context_char_spans=spans,
                original_input_positions=combined,
                aggregate=measure_positions(combined, heads),
                occurrences=[dict(context_char_span=span,
                    original_input_positions=source_positions(mapping,[span]),
                    metrics=measure_positions(source_positions(mapping,[span]),heads)) for span in spans])


def capacity_summary(trace):
    capacities = [[h['prefill_capacity'] for h in l['heads']] for l in trace['layers']]
    allocations = [l.get('allocation') for l in trace['layers']]
    return dict(min=min(map(min,capacities)),max=max(map(max,capacities)),
                total=sum(map(sum,capacities)), per_layer_head=capacities,
                allocation_modes=sorted({a['mode'] for a in allocations if a}),
                allocations=allocations)


def load_question(run_dir, question_id):
    run_dir = Path(run_dir)
    mapping = derive_mapping(read_json(run_dir/'input_maps'/f'{question_id}.json.gz'))
    traces = {m:read_json(run_dir/'main'/'traces'/m/m/f'{question_id}.json.gz') for m in METHODS}
    return mapping, traces
