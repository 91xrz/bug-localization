import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from bug_localization import rghr_knowledge as k
from bug_localization.rghr_graph import parse_source, resolve_snapshot
from build_rghr_graph import frozen_test


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.paths = ['pkg/front.py', 'pkg/worker.py', 'pkg/unrelated.py']
        raw = [b'from .worker import execute\ndef sendSignal():\n    return execute()',
               b'def execute():\n    "Calculate cumulative penalty"\n    return 1',
               b'def unknown(): return 1']
        self.graph = resolve_snapshot({p: parse_source(r) for p, r in zip(self.paths, raw)})
        self.query = dict(context='front', functionality='signal', logic='penalty', conflict='unknown')

    def test_prefixes_and_neighbours(self):
        scores = k.knowledge(self.graph, self.paths, self.query)
        self.assertEqual(set(scores), set(k.KEYS))
        self.assertTrue(all(arr.shape == (3, 3) for arr in scores.values()))
        self.assertEqual(scores['K0'][0].tolist(), [1, 0, 0])
        self.assertEqual(scores['K1'][1].tolist(), [1, 0, 0])
        self.assertEqual(scores['K1'][2].tolist(), [0, 0, 0])
        self.assertEqual(scores['K2'][2].tolist(), [0, 1, 0])
        self.assertEqual(scores['K3'][1].tolist(), [1, 1, 0])
        self.assertTrue(all(arr[:, 2].sum() == 0 for arr in scores.values()))

    def test_unknown_terms_and_empty_queries(self):
        self.query.update(context='front nonexistent', functionality='of the', logic='')
        for arr in k.knowledge(self.graph, self.paths, self.query).values():
            self.assertGreater(arr[0, 0], 0)
            self.assertLess(arr[0, 0], 1)
            self.assertTrue((arr[1:] == 0).all())
        with self.assertRaises(ValueError):
            k.knowledge(self.graph, self.paths[:2], self.query)

    def test_path_order_and_conflict_independence(self):
        a = k.knowledge(self.graph, self.paths, self.query)
        b = k.knowledge(self.graph, self.paths[::-1], {**self.query, 'conflict': 'front'})
        for name in k.KEYS:
            np.testing.assert_array_equal(a[name], b[name][:, ::-1])

    def test_load_validates_checksums_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'graph.json.sha256').write_text('graph')
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **k.knowledge(self.graph, self.paths, self.query))
            data = buffer.getvalue()
            archive = folder / '0001.npz'
            archive.write_bytes(data)
            info = dict(meta={'position': 1}, version=k.VERSION, graph='graph',
                        path_digest=k.path_digest(self.paths), npz=hashlib.sha256(data).hexdigest())
            (folder / '0001.json').write_text(json.dumps(info))
            with patch.object(k, 'CACHE', folder), patch.object(k, 'graph_path', return_value=folder/'graph.json.gz'):
                k.load_knowledge(1, self.paths)
                with self.assertRaisesRegex(ValueError, 'identity'):
                    k.load_knowledge(1, self.paths[::-1])
                archive.write_bytes(data + b'x')
                with self.assertRaisesRegex(ValueError, 'identity'):
                    k.load_knowledge(1, self.paths)

    def test_no_confirmation_read_without_lock(self):
        with patch('build_rghr_graph.read', side_effect=AssertionError('Unexpected file read')):
            with self.assertRaisesRegex(ValueError, 'Missing confirmation lock'):
                frozen_test(None, None)


if __name__ == '__main__':
    unittest.main()
