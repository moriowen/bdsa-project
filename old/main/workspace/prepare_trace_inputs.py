#!/usr/bin/env python3
"""Map frozen input positions to original Unicode text, offline/tokenizer only."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import string

from prepare_main_inputs import frozen_sources, load_main_inputs

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def render_with_spans(template, source):
    parts, spans, cursor = [], [], 0
    for literal, field, spec, conversion in string.Formatter().parse(template):
        parts.append(literal)
        cursor += len(literal)
        if field is not None:
            require(field in ('context', 'input') and not spec and not conversion,
                    'Unexpected prompt substitution')
            value = source[field]
            spans.append({'field': field, 'start': cursor, 'end': cursor + len(value)})
            parts.append(value)
            cursor += len(value)
    return ''.join(parts), spans


def build_map(row, source, template, tokenizer):
    content, content_spans = render_with_spans(template, source)
    require(content == template.format(context=source['context'], input=source['input']),
            'Prompt span rendering differs')
    text = tokenizer.apply_chat_template([{'role': 'user', 'content': content}],
                                         tokenize=False, add_generation_prompt=True)
    content_start = text.find(content)
    require(content_start >= 0 and text.find(content, content_start + 1) == -1,
            'Content must have one unambiguous occurrence in rendered chat')
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    tokens, offsets = encoded['input_ids'], encoded['offset_mapping']
    require(tokens == row['input_ids'], 'Mapped token sequence differs from frozen input')
    token_sha = hashlib.sha256(json.dumps(tokens, separators=(',', ':')).encode()).hexdigest()
    require(token_sha == row['input_token_ids_sha256'], 'Frozen token hash differs')
    require(len(offsets) == len(tokens), 'Offset count mismatch')
    spans = [{**span, 'start': span['start'] + content_start,
              'end': span['end'] + content_start} for span in content_spans]
    pieces = tokenizer.convert_ids_to_tokens(tokens)
    records = []
    previous_start = 0
    for position, (token, offset, piece) in enumerate(zip(tokens, offsets, pieces)):
        start, end = map(int, offset)
        require(0 <= start <= end <= len(text), 'Tokenizer offset outside rendered input')
        require(start >= previous_start, 'Non-monotonic tokenizer offsets')
        previous_start = start
        overlaps = []
        for span in spans:
            lo, hi = max(start, span['start']), min(end, span['end'])
            if lo < hi:
                relative = [lo - span['start'], hi - span['start']]
                require(source[span['field']][relative[0]:relative[1]] == text[lo:hi],
                        'Original source substring mismatch')
                overlaps.append({'field': span['field'], 'char_span': relative})
        records.append({'position': position, 'token_id': token, 'token_piece': piece,
                        'formatted_char_span': [start, end], 'text': text[start:end],
                        'source_spans': overlaps})
    return {'schema_version': 1, 'question_id': row['id'],
            'evaluation_order': row.get('evaluation_order'),
            'input_token_ids_sha256': token_sha, 'input_token_count': len(tokens),
            'offset_unit': 'zero-based Unicode code points; half-open spans',
            'offset_note': 'Byte-level token pieces can share a character span; text is the original substring, not individual-token decoding.',
            'formatted_prompt': text, 'context': source['context'], 'question': source['input'],
            'formatted_source_spans': spans, 'tokens': records}


def materialize(output, root=ROOT):
    rows, data, provenance = load_main_inputs(root)
    prep, ids, _, _, template, _ = frozen_sources(root)
    expected_versions = {'transformers': '4.44.2', 'tokenizers': '0.19.1'}
    require({k: importlib.metadata.version(k) for k in expected_versions} == expected_versions,
            'Tokenizer runtime differs from frozen preparation')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(root / 'model_metadata'), use_fast=True,
                                              local_files_only=True, trust_remote_code=False)
    require(tokenizer.is_fast and hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
            == prep['chat_template_sha256'], 'Tokenizer template mismatch')
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    for row in rows:
        item = build_map(row, data[row['id']], template, tokenizer)
        path = output / (row['id'] + '.json.gz')
        blob = gzip.compress(json.dumps(item, ensure_ascii=False, separators=(',', ':')).encode(), mtime=0)
        if path.exists():
            require(path.read_bytes() == blob, 'Existing text map differs; do not overwrite')
        else:
            temporary = path.with_suffix('.tmp')
            temporary.write_bytes(blob)
            temporary.replace(path)
        files[path.name] = {'sha256': digest(path), 'bytes': len(blob),
                            'question_id': row['id'], 'input_token_ids_sha256': row['input_token_ids_sha256']}
    manifest = {'schema_version': 1, 'status': 'passed', 'question_count': len(rows),
                'ordered_ids': ids, 'sources': provenance, 'tokenizer_versions': expected_versions,
                'script_sha256': digest(__file__), 'files': files}
    target = output / 'manifest.json'
    if target.exists():
        require(json.loads(target.read_text()) == manifest, 'Existing text-map manifest differs')
    else:
        target.write_text(json.dumps(manifest, indent=2) + '\n')
    return {'status': 'passed', 'mapped_questions': len(rows), 'manifest_sha256': digest(target)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(materialize(args.output_dir)))


if __name__ == '__main__':
    main()
