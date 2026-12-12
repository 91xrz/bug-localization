import copy
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
import run_b_generator_retrieval as runner
from bug_localization import b_generator_swap as generator


META = dict(position=1, dataset_row=0, repository='owner/repo', issue_id=123,
            before_fix_sha='a' * 40, query_sha256='query', labels_sha256='labels')


def fixtures(count=73):
    documents, chunks = [], []
    for i in range(count):
        path = f'pkg/f{i:02d}.py'
        content = 'def ' + ('needle' if i == 60 else 'common' if i == 0 else f'function{i}') + '(): pass'
        documents.append(dict(file_path=path, content=content, sha256=hashlib.sha256(content.encode()).hexdigest()))
        for j in range(3):
            chunks.append(dict(chunk_id=f'{i:02d}-{j}', file_path=path,
                               embedding_text=f'{path} evidence {j}', start_line=j + 1, end_line=j + 1))

    def ranking(order, replacement=False):
        return [dict(rank=n, file_path=f'pkg/f{i:02d}.py', score=2 - n / count,
                     top_chunk_ids=[f'{i:02d}-{j}' for j in ([2, 0, 1] if replacement else [0, 1, 2])])
                for n, i in enumerate(order, 1)]

    original = dict(ranking=ranking(range(count)))
    new_order = ([60] + [i for i in range(count) if i != 60]) if count > 60 else list(reversed(range(count)))
    replacement = dict(ranking=ranking(new_order, True))
    return documents, chunks, original, replacement


def prepared_fixture(count=12):
    documents, chunks, original, replacement = fixtures(count)
    return runner.prepare_ab(META, 'needle common', ['pkg/f00.py'], original, replacement,
                             documents, chunks, 'Original report only', {})


class RetrievalTests(unittest.TestCase):
    def test_new_b_rebuilds_union_evidence_and_a_first_b_fill_without_gold(self):
        documents, chunks, original, replacement = fixtures()
        before = runner.prepare_ab(META, 'needle common', [], original, original, documents, chunks, 'report', {})
        after = runner.prepare_ab(META, 'needle common', ['absent.py'], original, replacement, documents, chunks, 'report', {})
        self.assertNotIn('pkg/f60.py', before['anchor'])
        self.assertIn('pkg/f60.py', after['anchor'])
        self.assertNotEqual(before['anchor']['pkg/f00.py'], after['anchor']['pkg/f00.py'])
        self.assertIn('pkg/f60.py', after['ab_order'])
        for path, ids in after['chunk_ids'].items():
            number = int(path[-5:-3])
            self.assertEqual(ids, [f'{number:02d}-0', f'{number:02d}-2', f'{number:02d}-1'])
        different_gold = runner.prepare_ab(META, 'needle common', ['pkg/f00.py'], original, replacement,
                                          documents, chunks, 'report', {})
        for key in ('anchor', 'anchor_matches', 'ab_order', 'prior', 'chunk_ids', 'documents'):
            self.assertEqual(after[key], different_gold[key])
        self.assertEqual(after['missing_gold'], ['absent.py'])

    def test_fresh_max_scores_all_new_evidence_and_joint_only_new_max_head(self):
        item = prepared_fixture()
        calls = []

        def infer(query, docs, settings):
            calls.append((query, docs, settings))
            if settings == {'max_tokens': 1536}:
                return [{'score': float(int(text.split('/f')[1][:2])), 'probability': .5, 'input_tokens': 1}
                        for text in docs]
            return [{'score': -100. if 'f11.py' in text else 0., 'probability': .5, 'input_tokens': 1}
                    for text in docs]

        scores = runner.complete_scores(item, infer, {'max_tokens': 1536}, {'max_tokens': 4096})
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1], [d['embedding_text'] for d in item['documents']])
        self.assertEqual(len(calls[1][1]), 10)
        self.assertTrue(all(call[0] == 'Original report only' for call in calls))
        self.assertEqual(scores['score_counts'], dict(reused_max=0, fresh_max=36, reused_joint=0, fresh_joint=10))
        self.assertEqual(scores['base'], [f'pkg/f{i:02d}.py' for i in range(11, -1, -1)])
        self.assertEqual(set(scores['joint_scores']), set(scores['base'][:10]))
        rankings = runner.finish_rankings(item, scores)
        self.assertNotEqual(rankings['ABC'][0], scores['base'][0])
        self.assertEqual(rankings['ABC'][10:], scores['base'][10:])
        self.assertEqual(set(rankings['ABC']), set(item['ab_order']))

    def test_nonfinite_or_missing_model_scores_stop(self):
        item = prepared_fixture()
        for infer in (lambda q, ds, cfg: [],
                      lambda q, ds, cfg: [{'score': float('nan')} for _ in ds]):
            with self.assertRaises(ValueError):
                runner.complete_scores(item, infer, {}, {})

    def test_generation_contract_checks_original_attempt_and_no_conflict_in_query(self):
        class TokenList(list):
            def tolist(self):
                return list(self)

        fake = SimpleNamespace(settings=generator.SETTINGS,
            identity={'generation_settings': generator.SETTINGS},
            tokenize=lambda payload: {'input_ids': [TokenList([1, 2])]},
            complete=lambda inputs: {'raw': json.dumps(dict(conflict='excluded conflict', context='context',
                functionality='function', logic='logic')), 'finished': True, 'output_tokens': 2})
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            runner.save(folder / 'generation_identity.json', fake.identity)
            record = generator.generate_one(fake, folder, META, 'report')
            value, _ = runner.validate_generation(folder, META, {'body': 'report'})
            self.assertEqual(value['query'], 'context\nfunction\nlogic')
            (folder / record['attempt'] / 'response.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'attempt checksum'):
                runner.validate_generation(folder, META, {'body': 'report'})

    def test_saved_query_vector_rejects_query_or_identity_misbinding(self):
        vector = np.array([1., 0.], dtype='<f4')
        identity = {'dimension': 2}
        saved = {'query': 'generated', 'embedding_identity': identity, 'vector': vector.tolist(),
                 'vector_sha256': hashlib.sha256(vector.tobytes()).hexdigest()}
        self.assertTrue(np.array_equal(runner.validate_query_vector(saved, {'query': 'generated'}, identity), vector))
        for changed in ({**saved, 'query': 'other'}, {**saved, 'embedding_identity': {'dimension': 2, 'other': 1}},
                        {**saved, 'vector': [0., 1.]}):
            with self.assertRaises(ValueError):
                runner.validate_query_vector(changed, {'query': 'generated'}, identity)

    def test_fresh_query_control_bypasses_cache_and_restores_database_on_error(self):
        original = sqlite3.connect(':memory:')
        cache = SimpleNamespace(query=lambda body: (np.array([1., 0.], dtype='<f4'), {'text': body}))
        encoder = SimpleNamespace(database=original)

        def infer(body):
            self.assertIsNot(encoder.database, original)
            self.assertEqual(encoder.database.execute('SELECT count(*) FROM vectors').fetchone(), (0,))
            return np.array([1., 0.], dtype='<f4'), {'text': body}

        encoder.query = infer
        self.assertEqual(runner.verify_fresh_query(encoder, cache, 'report')['status'], 'passed')
        self.assertIs(encoder.database, original)
        encoder.query = Mock(side_effect=RuntimeError('infrastructure'))
        with self.assertRaises(RuntimeError):
            runner.verify_fresh_query(encoder, cache, 'report')
        self.assertIs(encoder.database, original)
        original.close()

    def test_score_infrastructure_exception_leaves_position_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'arm'
            protocol = {'max_config': {}, 'joint_config': {}, 'model_identity': {}, 'query_embedding_identity': {}}
            runner.save(folder / 'downstream_protocol.json', protocol)
            item = prepared_fixture()
            item.update(protocol_sha256=runner.sha256_file(folder / 'downstream_protocol.json'),
                        generation_sha256='generation', a_result_sha256='a')
            runner.save_sealed(folder / 'prepared/0001.json', item)
            values = ({}, protocol, {'samples': [META]}, [{'body': 'body'}], [{'result_sha256': 'a'}])
            with patch.object(runner, 'context', return_value=values), \
                 patch.object(runner, 'validate_generation', return_value=({'status': 'ok'}, 'generation')), \
                 patch.object(runner, 'verify_prepared_lineage'), \
                 patch.object(runner, 'LocalReranker') as model:
                model.return_value.identity = {}
                model.return_value.score.side_effect = RuntimeError('CUDA out of memory')
                with self.assertRaisesRegex(RuntimeError, 'CUDA out of memory'):
                    runner.run_score(root / 'config.json', root, 'arm', None)
            self.assertFalse((folder / 'scored/0001.json').exists())
            status = runner.read(folder / 'score/summary.json')
            self.assertEqual(status['pending_samples'], 1)
            self.assertEqual(status['failed_samples'], 0)

    def test_terminal_generation_failure_never_calls_reranker(self):
        failure = {'status': 'failed'}
        infer = Mock(side_effect=AssertionError('must not infer'))
        scores = runner.complete_scores(failure, infer, {}, {})
        self.assertEqual(runner.finish_rankings(failure, scores), dict.fromkeys(runner.METHODS, []))
        infer.assert_not_called()

    def test_resume_identity_and_original_full_positions_are_strict(self):
        item = {**META, 'protocol_sha256': 'p', 'generation_sha256': 'g', 'a_result_sha256': 'a'}
        runner.verify_resumed(item, META, 'p', 'g', {'result_sha256': 'a'})
        for changed in ({**item, 'position': 2}, {**item, 'generation_sha256': 'other'}):
            with self.assertRaises(ValueError):
                runner.verify_resumed(changed, META, 'p', 'g')
        self.assertEqual(runner.positions_from_argument('1374,1,1163', 2294), [1, 1163, 1374])
        self.assertEqual(len(runner.positions_from_argument(None, 2294)), 2294)
        for values in ('0', '2295', '1,1'):
            with self.assertRaises(ValueError):
                runner.positions_from_argument(values, 2294)


if __name__ == '__main__':
    unittest.main()
