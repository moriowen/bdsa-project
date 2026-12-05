"""Trace provenance and interruption tests; no ML imports or inference."""
import copy
import gzip
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_pilot as runner
import test_main_runner as fixtures


class TraceRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.MainRunnerTests.setUpClass()

    def fixture(self, folder):
        base = fixtures.MainRunnerTests()
        base.config = copy.deepcopy(base.config)
        base.config['diagnostics'] = {'retained_positions': True}
        result, meta, protocol, identity, rows = base.resume_files(folder, complete=True)
        identity['trace_code_sha256'] = 'trace-module-hash'
        metadata = runner.load_json(meta)
        metadata['trace_code_sha256'] = identity['trace_code_sha256']
        records = [json.loads(line) for line in result.read_text().splitlines()]
        for row, record in zip(rows, records):
            relative = runner.trace_relative_path('snapkv', 'snapkv', row['id'])
            trace = folder / relative
            trace.parent.mkdir(parents=True, exist_ok=True)
            ident = runner.trace_identity(row, 'snapkv', base.config, 'snapkv')
            payload = {'status': 'passed', 'schema_version': 1, 'method': 'snapkv',
                       'input_length': row['input_token_count'], 'identity': ident,
                       'generated_token_ids': record['generated_token_ids']}
            with gzip.open(trace, 'wt', encoding='utf-8') as stream:
                json.dump(payload, stream)
            record['retained_position_trace'] = {'status': 'passed', 'schema_version': 1,
                'path': relative.as_posix(), 'bytes': trace.stat().st_size,
                'sha256': runner.file_sha256(trace), 'identity': ident,
                'trace_code_sha256': identity['trace_code_sha256']}
        result.write_text(''.join(json.dumps(record) + '\n' for record in records))
        metadata['result_sha256'] = runner.file_sha256(result)
        meta.write_text(json.dumps(metadata))
        return (result, meta, protocol, identity, rows, base.config), records

    def write_records(self, args, records):
        args[0].write_text(''.join(json.dumps(record) + '\n' for record in records))
        meta = runner.load_json(args[1])
        meta['result_sha256'] = runner.file_sha256(args[0])
        args[1].write_text(json.dumps(meta))

    def test_complete_trace_is_required_before_success_can_be_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, records = self.fixture(Path(tmp))
            _, reusable = runner.load_resume_records(*args)
            self.assertEqual(set(reusable), {'0', '1'})
            del records[0]['retained_position_trace']
            self.write_records(args, records)
            with self.assertRaisesRegex(ValueError, 'lacks a passed'):
                runner.load_resume_records(*args)

    def test_missing_or_corrupt_trace_is_not_silently_regenerated(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, records = self.fixture(Path(tmp))
            path = Path(tmp) / records[0]['retained_position_trace']['path']
            saved = path.read_bytes()
            path.unlink()
            with self.assertRaisesRegex(ValueError, 'file is missing'):
                runner.load_resume_records(*args)
            path.write_bytes(saved[:-1] + bytes([saved[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, 'checksum differs'):
                runner.load_resume_records(*args)

    def test_rehashed_wrong_question_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, records = self.fixture(Path(tmp))
            metadata = records[0]['retained_position_trace']
            path = Path(tmp) / metadata['path']
            with gzip.open(path, 'rt', encoding='utf-8') as stream:
                payload = json.load(stream)
            payload['identity']['question_id'] = 'different-question'
            with gzip.open(path, 'wt', encoding='utf-8') as stream:
                json.dump(payload, stream)
            metadata.update(bytes=path.stat().st_size, sha256=runner.file_sha256(path))
            self.write_records(args, records)
            with self.assertRaisesRegex(ValueError, 'payload identity differs'):
                runner.load_resume_records(*args)

    def test_rehashed_wrong_generated_tokens_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, records = self.fixture(Path(tmp))
            metadata = records[0]['retained_position_trace']
            path = Path(tmp) / metadata['path']
            with gzip.open(path, 'rt', encoding='utf-8') as stream:
                payload = json.load(stream)
            payload['generated_token_ids'] = [5, 128009]
            with gzip.open(path, 'wt', encoding='utf-8') as stream:
                json.dump(payload, stream)
            metadata.update(bytes=path.stat().st_size, sha256=runner.file_sha256(path))
            self.write_records(args, records)
            with self.assertRaisesRegex(ValueError, 'output differs'):
                runner.load_resume_records(*args)

    def test_trace_source_change_blocks_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, records = self.fixture(Path(tmp))
            args[3]['trace_code_sha256'] = 'changed-code'
            with self.assertRaisesRegex(ValueError, 'trace_code_sha256'):
                runner.load_resume_records(*args)

    def test_repeat_trace_cannot_be_substituted_for_initial_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, records = self.fixture(Path(tmp))
            records[0]['retained_position_trace']['path'] = 'traces/snapkv/snapkv.repeat/0.json.gz'
            self.write_records(args, records)
            with self.assertRaisesRegex(ValueError, 'path does not match'):
                runner.load_resume_records(*args)

    def test_trace_path_cannot_escape_or_use_a_different_method(self):
        for value in ('../outside', '/outside', '..', ''):
            with self.assertRaises(ValueError):
                runner.trace_relative_path('snapkv', 'snapkv', value)

    def test_interrupted_orphan_trace_is_preserved_before_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            row = {'id': 'q', 'input_token_ids_sha256': 'inputhash', 'input_token_count': 100}
            config = {'protocol_version': 'main-3-ice-1', 'diagnostics': {'retained_positions': True}}
            args = SimpleNamespace(method='snapkv', output_dir=folder)
            path = folder / runner.trace_relative_path('snapkv', 'snapkv', 'q')
            path.parent.mkdir(parents=True)
            path.write_bytes(b'old-orphan-trace')
            with patch.object(runner, 'execute_question', side_effect=RuntimeError('failed before new trace')):
                with self.assertRaisesRegex(RuntimeError, 'before new trace'):
                    runner.execute_record_question(None, None, None, row, config, args, None, 'snapkv')
            self.assertFalse(path.exists())
            archived = list((path.parent / 'attempts/q').glob('*.json.gz'))
            self.assertEqual(len(archived), 1)
            self.assertEqual(archived[0].read_bytes(), b'old-orphan-trace')

    def test_nontracing_protocol_keeps_existing_call_signature(self):
        args = SimpleNamespace(method='snapkv')
        with patch.object(runner, 'execute_question', return_value={'prediction': 'a'}) as execute:
            result = runner.execute_record_question('m', 't', 'g', {'id': 'q'}, {}, args, 'torch', 'snapkv')
        execute.assert_called_once_with('m', 't', 'g', {'id': 'q'}, {}, 'snapkv', 'torch')
        self.assertEqual(result, {'prediction': 'a'})

    def test_traced_generation_returns_verified_relative_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            args = SimpleNamespace(method='snapkv', output_dir=folder)
            row = {'id': 'q', 'input_token_ids_sha256': 'inputhash', 'input_token_count': 100}
            config = {'protocol_version': 'main-3-ice-1', 'diagnostics': {'retained_positions': True}}
            def generate(model, tokenizer, generation, item, settings, method, torch,
                         trace_path=None, trace_record_identity=None):
                self.assertEqual(trace_path, folder / 'traces/snapkv/snapkv/q.json.gz')
                self.assertEqual(trace_record_identity['question_id'], 'q')
                trace_path.parent.mkdir(parents=True)
                payload = {'schema_version': 1, 'status': 'passed', 'method': method,
                           'input_length': item['input_token_count'], 'identity': trace_record_identity,
                           'generated_token_ids': [128009]}
                with gzip.open(trace_path, 'wt', encoding='utf-8') as stream:
                    json.dump(payload, stream)
                return {'generated_token_ids': [128009], 'prediction': '', 'retained_position_trace': {
                    'schema_version': 1, 'status': 'passed', 'path': str(trace_path),
                    'bytes': trace_path.stat().st_size, 'sha256': runner.file_sha256(trace_path)}}
            with patch.object(runner, 'execute_question', side_effect=generate), \
                 patch.object(runner, 'trace_code_sha256', return_value='module-hash'):
                result = runner.execute_record_question(None, None, None, row, config, args, None, 'snapkv')
            metadata = result['retained_position_trace']
            self.assertEqual(metadata['path'], 'traces/snapkv/snapkv/q.json.gz')
            self.assertEqual(metadata['trace_code_sha256'], 'module-hash')


if __name__ == '__main__':
    unittest.main()
