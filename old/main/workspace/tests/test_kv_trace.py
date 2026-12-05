"""Standard-library tests: provenance, index capture and corrupt traces; no ML."""
import copy
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kv_trace import TraceRecorder, validate_head, validate_trace_file


class Tensor:
    """Tiny exact tensor substitute, solely for deterministic structural tests."""
    def __init__(self, data, shape=None):
        if shape is None:
            def describe(x):
                return (len(x),) + describe(x[0]) if isinstance(x, (tuple, list)) and x else (() if not isinstance(x, (tuple, list)) else (0,))
            shape = describe(data)
            def flatten(x):
                if isinstance(x, (list, tuple)):
                    return [value for child in x for value in flatten(child)]
                return [x]
            data = flatten(data)
        self.data, self.shape = list(data), tuple(shape)
        assert len(self.data) == math.prod(self.shape)

    def at(self, coordinate):
        offset = 0
        for value, width in zip(coordinate, self.shape):
            offset = offset * width + value
        return self.data[offset]

    def __getitem__(self, selectors):
        if not isinstance(selectors, tuple):
            selectors = (selectors,)
        selectors += (slice(None),) * (len(self.shape) - len(selectors))
        ranges, shape = [], []
        for selector, width in zip(selectors, self.shape):
            if isinstance(selector, int):
                ranges.append([selector % width])
            else:
                values = list(range(width))[selector]
                ranges.append(values)
                shape.append(len(values))
        return Tensor([self.at(coordinate) for coordinate in itertools.product(*ranges)], shape)

    def __int__(self):
        assert self.shape == ()
        return int(self.data[0])

    def __len__(self):
        return self.shape[0]

    def reshape(self, *shape):
        if -1 in shape:
            known = math.prod(value for value in shape if value != -1)
            shape = tuple(len(self.data) // known if value == -1 else value for value in shape)
        return Tensor(self.data, shape)

    def expand(self, *shape):
        shape = tuple(old if new == -1 else new for old, new in zip(self.shape, shape))
        assert all(old == new or old == 1 for old, new in zip(self.shape, shape))
        return Tensor([self.at(tuple(0 if old == 1 else value for old, value in zip(self.shape, coordinate)))
                       for coordinate in itertools.product(*(range(width) for width in shape))], shape)

    def gather(self, dim, indices):
        data = []
        for coordinate in itertools.product(*(range(width) for width in indices.shape)):
            original = list(coordinate)
            original[dim] = indices.at(coordinate)
            data.append(self.at(original))
        return Tensor(data, indices.shape)

    def tolist(self):
        def nesting(data, shape):
            if not shape:
                return data[0]
            width = math.prod(shape[1:])
            return [nesting(data[index * width:(index + 1) * width], shape[1:]) for index in range(shape[0])]
        return nesting(self.data, self.shape)

    def detach(self):
        return self

    def cpu(self):
        return self


def cat(tensors, dim=0):
    shape = list(tensors[0].shape)
    shape[dim] = sum(t.shape[dim] for t in tensors)
    data = []
    for coordinate in itertools.product(*(range(width) for width in shape)):
        index = coordinate[dim]
        for tensor in tensors:
            if index < tensor.shape[dim]:
                current = list(coordinate)
                current[dim] = index
                data.append(tensor.at(current))
                break
            index -= tensor.shape[dim]
    return Tensor(data, shape)


FAKE_TORCH = SimpleNamespace(cat=cat, equal=lambda a, b: a.shape == b.shape and a.data == b.data)


def model(heads=2, layers=1):
    return SimpleNamespace(config=SimpleNamespace(num_key_value_heads=heads, num_attention_heads=heads * 4),
                           model=SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace()) for _ in range(layers)]))


def config(method):
    return {'methods': {method: {'window_size': 2}}}


def selected(keys, values, positions, window=2, flattened=False):
    ks, vs = [], []
    for head, row in enumerate(positions):
        indices = Tensor(row).reshape(1, 1, -1, 1).expand(1, 1, -1, keys.shape[-1])
        k = cat([keys[:, head:head + 1].gather(2, indices), keys[:, head:head + 1, -window:]], 2)
        v = cat([values[:, head:head + 1].gather(2, indices), values[:, head:head + 1, -window:]], 2)
        ks.append(k.reshape(-1, keys.shape[-1]) if flattened else k)
        vs.append(v.reshape(-1, keys.shape[-1]) if flattened else v)
    return cat(ks, 0 if flattened else 1), cat(vs, 0 if flattened else 1)


class TraceTests(unittest.TestCase):
    def test_fullkv_roundtrip_and_decode_mapping(self):
        with TraceRecorder(model(), 'FullKV', {}, 6) as rec:
            pass
        cache = {'layers': [{'layer_index': 0, 'head_lengths': [6, 6]}]}
        rec.validate_cache(cache)
        identity = {'question_id': 'example', 'input_token_ids_sha256': 'abc', 'method': 'FullKV'}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'trace.json.gz'
            meta = rec.export(path, [20, 21, 99], identity)
            self.assertEqual(meta['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
            result = validate_trace_file(path, 6, 'FullKV', identity, [20, 21, 99], cache)
            self.assertEqual(result['decode_appended_positions'], [
                {'position': 6, 'generated_token_index': 0, 'token_id': 20},
                {'position': 7, 'generated_token_index': 1, 'token_id': 21}])
            with self.assertRaisesRegex(ValueError, 'another question'):
                validate_trace_file(path, expected_identity={'question_id': 'different'})
            with self.assertRaisesRegex(ValueError, 'another generated'):
                validate_trace_file(path, expected_generated_token_ids=[20, 99])
            # mtime=0 gives stable gzip bytes for the same payload.
            before = path.read_bytes()
            rec.export(path, [20, 21, 99], identity)
            self.assertEqual(before, path.read_bytes())

    def test_requires_measured_cache_validation(self):
        with TraceRecorder(model(), 'FullKV', {}, 6) as rec:
            pass
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'cache lengths'):
                rec.export(Path(tmp) / 'trace.gz', [1])
        with self.assertRaisesRegex(ValueError, 'cache lengths'):
            rec.validate_cache({'layers': [{'layer_index': 0, 'head_lengths': [6, 5]}]})

    def fixtures(self, method):
        rec = TraceRecorder(model(), method, config(method), 6)
        rec.torch = FAKE_TORCH
        keys = Tensor(list(range(24)), (1, 2, 6, 2))
        values = Tensor(list(range(100, 124)), (1, 2, 6, 2))
        score = Tensor([[[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]]])
        return rec, keys, values, score

    def test_actual_snap_selection_and_corrupt_gather_rejected(self):
        rec, keys, values, score = self.fixtures('snapkv')
        positions = [[3, 1], [0, 2]]
        local = {'merge': None, 'indices': Tensor([positions]).reshape(1, 2, 2, 1).expand(1, 2, 2, 2),
                 'attn_cache': score, 'capacity': 2, 'window_size': 2}
        entry = {'keys': keys, 'values': values, 'kind': 'uniform_or_layer_budget', 'layer': 0}
        returned = selected(keys, values, positions)
        rec._capture(entry, local, returned)
        self.assertEqual(rec.layers[0]['heads'][0]['retained_prompt_positions'], [3, 1, 4, 5])
        self.assertEqual(rec.layers[0]['heads'][0]['selected_historical_scores'], [4.0, 2.0])
        self.assertEqual(keys.data, list(range(24)))
        broken, _, _, _ = self.fixtures('snapkv')
        wrong = Tensor(returned[0].data, returned[0].shape)
        wrong.data[0] += 1
        with self.assertRaisesRegex(ValueError, 'actual returned K'):
            broken._capture(entry, local, (wrong, returned[1]))

    def test_ada_allocation_metadata_roundtrip_and_tampering(self):
        rec, keys, values, score = self.fixtures('adakv')
        cluster = SimpleNamespace(window_size=2, base_capacity=2, floor_ratio=0.2, floor_capacity=0, normalize=True)
        ranks = [Tensor([[[3, 2, 1, 0]]]), Tensor([[[0, 1, 2, 3]]])]
        local = {'self': cluster, 'attn_score': score, 'sorted_attn_score_indices': ranks,
                 'head_adaptive_capacity': Tensor([[2, 2]]), 'sorted_indices': Tensor([[0, 0, 1, 1]]),
                 'ratio_weight': Tensor([[[0.7], [0.8]]])}
        entry = {'keys': keys, 'values': values, 'kind': 'adaptive_head_budget', 'layer': 0}
        rec._capture(entry, local, selected(keys, values, [[3, 2], [0, 1]], flattened=True))
        rec.finished = True
        cache = {'layers': [{'layer_index': 0, 'head_lengths': [4, 4]}]}
        rec.validate_cache(cache)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'trace.gz'
            rec.export(path, [7], {'question_id': 'q'})
            payload = validate_trace_file(path, expected_cache=cache)
            self.assertEqual(payload['layers'][0]['allocation']['normalization_ratio_per_head'], [0.7, 0.8])
            self.assertEqual(payload['decode_appended_positions'], [])
            payload['layers'][0]['allocation']['counts_before_floor'][0] = 3
            path.write_bytes(gzip.compress(json.dumps(payload).encode()))
            with self.assertRaisesRegex(ValueError, 'pre-floor'):
                validate_trace_file(path)

    def test_head_fixed_capacity_matches_actual_ragged_layout(self):
        rec, keys, values, score = self.fixtures('headkv')
        cluster = SimpleNamespace(window_size=2, layer_idx=0, head_adaptive_capacity=Tensor([[1, 1, 1, 1, 3, 3, 3, 3]]), gqa_score_agg='mean')
        local = {'self': cluster, 'attn_score': score,
                 'sorted_attn_score_indices': [Tensor([[[3, 2, 1, 0]]]), Tensor([[[0, 1, 2, 3]]])],
                 'head_capacity_row': Tensor([1, 3])}
        entry = {'keys': keys, 'values': values, 'kind': 'fixed_head_budget', 'layer': 0}
        rec._capture(entry, local, selected(keys, values, [[3], [0, 1, 2]], flattened=True))
        self.assertEqual([head['prefill_capacity'] for head in rec.layers[0]['heads']], [3, 5])
        rec.finished = True
        rec.validate_cache({'layers': [{'layer_index': 0, 'head_lengths': [3, 5]}]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'trace.gz'
            rec.export(path, [2, 3])
            payload = validate_trace_file(path)
            self.assertEqual(payload['retained_prompt_positions'], 8)
            payload['layers'][0]['factory_head_lengths'] = [3, 5]
            payload['layers'][0]['factory_cu_klen'] = [0, 3, 8]
            path.write_bytes(gzip.compress(json.dumps(payload).encode()))
            validate_trace_file(path)
            payload['layers'][0]['factory_cu_klen'] = [0, 3, 9]
            path.write_bytes(gzip.compress(json.dumps(payload).encode()))
            with self.assertRaisesRegex(ValueError, 'ragged-cache'):
                validate_trace_file(path)
            payload['layers'][0]['factory_cu_klen'] = [0, 3, 8]
            payload['layers'][0]['allocation']['query_head_capacity_row'][0] = 5
            path.write_bytes(gzip.compress(json.dumps(payload).encode()))
            with self.assertRaisesRegex(ValueError, 'query-to-KV'):
                validate_trace_file(path)

    def test_real_profile_observes_call_arguments_and_uninstalls_after_prefill(self):
        keys = Tensor(list(range(24)), (1, 2, 6, 2))
        values = Tensor(list(range(100, 124)), (1, 2, 6, 2))

        def actual_selection(key_states, value_states):
            merge, capacity = None, 2
            window_size = 2
            attn_cache = Tensor([[[1., 2., 3., 4.], [4., 3., 2., 1.]]])
            indices = Tensor([[[3, 1], [0, 2]]]).reshape(1, 2, 2, 1).expand(1, 2, 2, 2)
            # Rebind input names as Factory does: the observer must use CALL inputs.
            key_states, value_states = selected(key_states, value_states, [[3, 1], [0, 2]])
            return key_states, value_states

        class Attention:
            def __init__(self):
                self.pre, self.post = [], []
            def register_forward_pre_hook(self, callback):
                self.pre.append(callback)
                return SimpleNamespace(remove=lambda: self.pre.remove(callback))
            def register_forward_hook(self, callback):
                self.post.append(callback)
                return SimpleNamespace(remove=lambda: self.post.remove(callback))
            def __call__(self):
                for callback in self.pre:
                    callback(self, ())
                result = actual_selection(keys, values)
                for callback in self.post:
                    callback(self, (), result)
                return result

        attentions = [Attention(), Attention()]
        m = model(layers=2)
        m.model.layers = [SimpleNamespace(self_attn=a) for a in attentions]
        fake_factory = SimpleNamespace(_select_topk_kv=actual_selection, __file__=str(ROOT / 'kv_trace.py'))
        def load(name):
            return FAKE_TORCH if name == 'torch' else fake_factory
        original_profile = sys.getprofile()
        self.assertIsNone(original_profile)
        with patch('kv_trace.importlib.import_module', side_effect=load):
            with TraceRecorder(m, 'snapkv', config('snapkv'), 6) as rec:
                attentions[0]()
                self.assertIsNotNone(sys.getprofile())
                attentions[1]()
                self.assertIsNone(sys.getprofile())
            self.assertEqual(set(rec.layers), {0, 1})
            self.assertTrue(all(not a.pre and not a.post for a in attentions))
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                with TraceRecorder(m, 'snapkv', config('snapkv'), 6):
                    raise RuntimeError('interrupted')
            self.assertIsNone(sys.getprofile())
            self.assertTrue(all(not a.pre and not a.post for a in attentions))

    def test_duplicate_positions_and_wrong_recent_mapping_rejected(self):
        head = {'prefill_capacity': 4, 'historical_positions': [1, 1], 'recent_positions': [4, 5],
                'retained_prompt_positions': [1, 1, 4, 5], 'candidate_scores': [1, 2, 3, 4], 'selected_historical_scores': [2, 2]}
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            validate_head(head, 6, 2)
        head.update(historical_positions=[1, 2], retained_prompt_positions=[1, 2, 4, 5], selected_historical_scores=[2, 3])
        head['recent_positions'] = [3, 4]
        with self.assertRaisesRegex(ValueError, 'recent-window'):
            validate_head(head, 6, 2)


if __name__ == '__main__':
    unittest.main()
