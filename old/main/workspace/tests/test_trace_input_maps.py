import hashlib
import json
import unittest

from prepare_trace_inputs import build_map, render_with_spans


class CharacterTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return '<user>' + messages[0]['content'] + '<assistant>'

    def __call__(self, text, **kwargs):
        return {'input_ids': [ord(c) for c in text],
                'offset_mapping': [(i, i + 1) for i in range(len(text))]}

    def convert_ids_to_tokens(self, tokens):
        return [chr(token) for token in tokens]


class InputMapTests(unittest.TestCase):
    def fixture(self):
        source = {'context': 'V+ と V−. {input} also occurs.', 'input': 'V−?'}
        template = 'Read: {context}\nQuestion: {input}\nAnswer:'
        tokenizer = CharacterTokenizer()
        text = tokenizer.apply_chat_template([{'content': template.format(**source)}])
        tokens = [ord(c) for c in text]
        row = {'id': 'example', 'input_ids': tokens, 'input_token_ids_sha256':
               hashlib.sha256(json.dumps(tokens, separators=(',', ':')).encode()).hexdigest()}
        return row, source, template, tokenizer

    def test_source_spans_round_trip_unicode_and_literal_braces(self):
        row, source, template, tokenizer = self.fixture()
        result = build_map(row, source, template, tokenizer)
        self.assertEqual(result['input_token_count'], len(row['input_ids']))
        found = {'context': [], 'input': []}
        for token in result['tokens']:
            for span in token['source_spans']:
                field = span['field']; lo, hi = span['char_span']
                self.assertEqual(token['text'], source[field][lo:hi])
                found[field].append(token['text'])
        self.assertEqual(''.join(found['context']), source['context'])
        self.assertEqual(''.join(found['input']), source['input'])

    def test_tokenization_change_rejected(self):
        row, source, template, tokenizer = self.fixture()
        row['input_ids'][0] += 1
        with self.assertRaisesRegex(ValueError, 'frozen input'):
            build_map(row, source, template, tokenizer)

    def test_unknown_template_field_rejected(self):
        with self.assertRaisesRegex(ValueError, 'substitution'):
            render_with_spans('{answers}', {'answers': 'no'})


if __name__ == '__main__':
    unittest.main()
