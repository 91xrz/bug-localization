"""Tiny isolated checks for frozen-batch reuse. No model assets or network required."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/experiments'))
import rghr_rerank as rg
import run_frozen_distilled_baseline as rt


class FakeStudents:
    def __init__(self):
        self.bundle = SimpleNamespace(rt=rt)
        self.calls = []

    def score(self, stage, seed, query, texts):
        self.calls.append((stage, seed, query, texts))
        return [{'score': 1.5, 'input_tokens': 2} for _ in texts]


def document(i):
    return {'file_path': f'{i}.py', 'chunk_id': str(i), 'embedding_text': f'def_{i}'}


def fixture(n):
    docs = [document(i) for i in range(n)]
    paths = [d['file_path'] for d in docs]
    inp = {'query': 'visible body', 'documents': docs, 'packets': rt.canonical_packets(docs),
           'new_order': paths, 'status': 'ok'}
    chunks = [{'file_path': d['file_path'], 'chunk_id': d['chunk_id'], 'score': 1., 'input_tokens': 1} for d in docs]
    joint = [{'file_path': p, 'score': 1., 'input_tokens': 1} for p in paths[:10]]
    return inp, dict.fromkeys(paths, 0.), chunks, joint


class TestRerank(unittest.TestCase):
    def test_supplement_cache_keeps_model_stage_seed_and_batch_identity(self):
        with TemporaryDirectory() as root, patch.object(rg, 'OUTPUT', Path(root)):
            obj = rg.Students(SimpleNamespace(manifest='one'), 'replay')
            docs = [document(1), document(2)]
            rows = [{'score': 1., 'input_tokens': 4}, {'score': 0., 'input_tokens': 7}]
            with patch.object(obj, 'score', return_value=rows) as mocked:
                self.assertEqual(obj.supplement('max', 1, 'q', docs, ['a', 'b']), (rows, 'fresh'))
                self.assertEqual(obj.supplement('max', 1, 'q', docs, ['a', 'b']), (rows, 'cached'))
                mocked.assert_called_once()
            for args in [('joint', 1, 'q', docs), ('max', 2, 'q', docs), ('max', 1, 'Q', docs),
                         ('max', 1, 'q', docs[::-1])]:
                with self.assertRaisesRegex(RuntimeError, 'requires --device'):
                    obj.supplement(*args, ['a', 'b'])
            obj.bundle.manifest = 'two'
            with self.assertRaisesRegex(RuntimeError, 'requires --device'):
                obj.supplement('max', 1, 'q', docs, ['a', 'b'])

    def test_confirmation_fails_closed_before_selection(self):
        args = SimpleNamespace(split='test', run='frozen', method='B0', limit=None, lock=None, lock_sha256=None)
        with patch.object(rg, 'read', side_effect=AssertionError('unexpected file access')):
            with self.assertRaisesRegex(ValueError, 'confirmation lock'):
                rg.Bundle('test', args)
        with TemporaryDirectory() as d:
            args.lock = Path(d) / 'lock.json'
            rg.save(args.lock, {'run': 'confirm', 'method': 'frozen_proposal', 'family': 'roles',
                               'code': dict.fromkeys(['rghr.py','run_rghr.py','rghr_rerank.py'], 'bad')})
            args.lock_sha256 = rg.sha(args.lock)
            with self.assertRaisesRegex(ValueError, 'Locked code differs'):
                rg.verify_confirmation(args)
            args.run = 'other'
            with self.assertRaisesRegex(ValueError, 'Run or method'):
                rg.verify_confirmation(args)

    def test_upstream_failure_preserves_empty_budget_and_denominator(self):
        inp = {'status': 'failed', 'documents': [], 'new_order': [], 'packets': []}
        args = SimpleNamespace(run='confirm', method='method')
        meta = {'position': 7}
        with TemporaryDirectory() as d:
            path = Path(d) / '0007.json'
            rg.save(path, {'meta': meta, 'position': 7, 'status': 'failed',
                           'methods': {'B0': {'AB': [], 'B': [], 'prior': {}}}})
            path.with_suffix('.sha256').write_text(rg.sha(path))
            self.assertEqual(rg.proposal(None, meta, args, inp, {}, path), (inp, {}))
        self.assertEqual(rg.average([{'MAP@10': 0.0}, {'MAP@10': 1.0}]), {'MAP@10': .5})

    def test_position_replacement_compaction_and_expansion(self):
        docs = [document(i) for i in range(7)]
        paths = [f'{i}.py' for i in (0, 3, 4, 5, 6)]
        for added_count in (0, 1, 2, 3, 5):
            new = [document(i + 7) for i in range(added_count)]
            result = rg.fill_slots(docs, paths, new)
            self.assertCountEqual(result, [docs[0], *docs[3:], *new])
            self.assertEqual(result[0], docs[0])
            self.assertEqual(result[3:5], docs[3:5])
            if added_count >= 2:
                self.assertEqual(result[1:3], new[:2])

    def test_prior_only_resorts_head_no_model(self):
        inp, prior, chunks, joint = fixture(17)
        prior['4.py'] = 1.5
        prior['16.py'] = 1.5
        student, cost = FakeStudents(), Counter()
        result = rg.rerank(student, 20261203, inp, inp, prior, chunks, joint, cost)
        self.assertEqual(student.calls, [])
        self.assertEqual(result['ABC'][0], '4.py')
        self.assertEqual(result['ABC'][10:], inp['new_order'][10:])
        self.assertEqual((cost['max_replayed'], cost['joint_replayed']), (17, 10))

    def test_changed_max_tie_only_affects_first_joint_batch(self):
        inp, prior, chunks, joint = fixture(17)
        order = list(inp['new_order'])
        order[0], order[6] = order[6], order[0]
        student, cost = FakeStudents(), Counter()
        result = rg.rerank(student, 20261204, inp, dict(inp, new_order=order), prior, chunks, joint, cost)
        self.assertEqual(result['Max'], order)
        self.assertEqual([(s, seed, len(d)) for s, seed, _, d in student.calls], [('joint', 20261204, 8)])
        self.assertEqual((cost['joint_replayed'], cost['joint_fresh']), (2, 8))

    def test_changed_evidence_recomputes_exact_max_and_joint_batches(self):
        inp, prior, chunks, joint = fixture(32)
        docs = inp['documents'][:]
        docs[-1] = document(40)
        order = [d['file_path'] for d in docs]
        changed = dict(inp, documents=docs, packets=rt.canonical_packets(docs), new_order=order)
        student, cost = FakeStudents(), Counter()
        result = rg.rerank(student, 20261204, inp, changed, dict.fromkeys(order, 0.), chunks, joint, cost)
        self.assertEqual([len(d) for _, _, _, d in student.calls], [16, 8, 2])
        self.assertEqual(cost['max_replayed'], 16)
        self.assertEqual(cost['joint_replayed'], 0)
        self.assertEqual(set(result['ABC']), set(order))
        self.assertEqual(result['Max'][0], '16.py')

    def test_new_query_fails_closed(self):
        inp, prior, chunks, joint = fixture(3)
        with self.assertRaisesRegex(ValueError, 'query changed'):
            rg.rerank(FakeStudents(), 20261204, inp, dict(inp, query='new'), prior, chunks, joint, Counter())

    def test_replay_mode_refuses_to_impute_an_unseen_batch(self):
        with self.assertRaisesRegex(RuntimeError, 'requires --device'):
            rg.Students(None, 'replay').score('joint', 20261203, 'q', ['a'])

    def test_resume_tampering_detected(self):
        with TemporaryDirectory() as root:
            path = Path(root) / 'record.json'
            rg.seal(path, {'sample': 1})
            self.assertEqual(rg.sealed(path), {'sample': 1})
            path.write_bytes(path.read_bytes().replace(b'"sample":1', b'"sample":2'))
            with self.assertRaisesRegex(ValueError, 'Invalid sealed record'):
                rg.sealed(path)


if __name__ == '__main__':
    unittest.main()
