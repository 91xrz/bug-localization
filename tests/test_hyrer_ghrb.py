import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/experiments'))
sys.path.insert(0, str(ROOT / 'scripts/retrieval'))

from run_hyrer_ghrb import adapted_score, build_case_input, read, run, save, sha256_file
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
from audit_hyrer_ghrb import audit_prediction, json_sha


class HyRERGHRBInputTests(unittest.TestCase):
    def test_only_the_requested_seed_is_launched(self):
        with (tempfile.TemporaryDirectory() as tmp,
              patch('run_hyrer_ghrb.prepare_output', return_value={'selected_reports': 3}) as prepare,
              patch('run_hyrer_ghrb.subprocess.run', return_value=SimpleNamespace(returncode=0)) as worker):
            folder = Path(tmp).resolve()
            save(folder / 'context_preflight.json', {'status': 'passed'})
            run(folder, mode='smoke', seed=20261203)
            prepare.assert_called_once_with(folder, 'smoke', None, seed=20261203)
            worker.assert_called_once()
            self.assertEqual(worker.call_args.args[0][-2:], ['--seed', '20261203'])
            self.assertEqual(read(folder / 'status.json')['seeds'], [20261203])

    def test_prepared_file_and_independent_content_hash_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, data in (('input', {'query': '中文\nreport', 'new_order': ['Foo.java']}),
                               ('prior', {'Z.java': .75, 'A.java': 1.25})):
                path = Path(tmp) / (name + '.json')
                save(path, data, canonical=True)
                self.assertEqual(read(path), data)
                self.assertEqual(sha256_file(path), json_sha(data))

    def setUp(self):
        self.row = {
            'position': 93, 'dataset_row': 92, 'repository': 'checkstyle/checkstyle',
            'issue_id': 'checkstyle_checkstyle-10958', 'before_fix_sha': 'a' * 40,
            'body': 'Full original issue body\n' + ('details ' * 900), 'gold': ['src/Fix.java']}
        self.source_input = {
            'status': 'ok', 'query': 'older truncated query',
            'a': [{'rank': 1, 'file_path': 'src/Fix.java', 'score': 2.0},
                  {'rank': 2, 'file_path': 'src/Other.java', 'score': 1.0}],
            'b': [{'rank': 1, 'file_path': 'src/Other.java', 'score': 2.0},
                  {'rank': 2, 'file_path': 'src/Fix.java', 'score': 1.0}],
            'anchor': {'src/Fix.java': .5, 'src/Other.java': .25},
            'ids': {'src/Fix.java': ['chunk-fix'], 'src/Other.java': ['chunk-other']},
            'documents': [
                {'chunk_id': 'chunk-fix', 'file_path': 'src/Fix.java',
                 'embedding_text': 'class Fix {}'},
                {'chunk_id': 'chunk-other', 'file_path': 'src/Other.java',
                 'embedding_text': 'class Other {}'}]}

    def test_uses_full_original_report_and_frozen_selected_chunks(self):
        order = ['src/Other.java', 'src/Fix.java']
        with patch('run_current_baseline.rank_fixed', return_value=order):
            inp, prior, error = build_case_input(self.row, self.source_input,
                                                  {'status': 'ok'}, {})
        self.assertIsNone(error)
        self.assertEqual(inp['query'], self.row['body'])
        self.assertEqual(inp['new_order'], order)
        self.assertEqual([doc['file_path'] for doc in inp['documents']], order)
        self.assertEqual(prior, {'src/Other.java': .625, 'src/Fix.java': .75})
        self.assertEqual({packet['file_path'] for packet in inp['packets']}, set(order))
        self.assertNotIn('gold', inp)

    def test_failed_upstream_record_is_retained_with_empty_input(self):
        with patch('run_current_baseline.rank_fixed', side_effect=AssertionError('must not rank')):
            inp, prior, error = build_case_input(self.row,
                {'status': 'failed'}, {'status': 'failed', 'error': 'upstream retrieval failure'}, {})
        self.assertEqual(inp['status'], 'failed')
        self.assertEqual(inp['new_order'], [])
        self.assertEqual(inp['documents'], [])
        self.assertEqual(inp['packets'], [])
        self.assertEqual(prior, {})
        self.assertEqual(error, 'upstream retrieval failure')

    def test_adapted_score_keeps_frozen_max_joint_fusion(self):
        sys.path.insert(0, str(ROOT / 'scripts/experiments'))
        import run_frozen_distilled_baseline as frozen

        documents = [
            {'chunk_id': 'a', 'file_path': 'src/A.java', 'embedding_text': 'class A {}'},
            {'chunk_id': 'b', 'file_path': 'src/B.java', 'embedding_text': 'class B {}'}]
        paths = ['src/A.java', 'src/B.java']
        inp = {'status': 'ok', 'query': 'complete report', 'new_order': paths,
               'documents': documents, 'packets': frozen.canonical_packets(documents),
               'position': 1, 'dataset_row': 0, 'repository': 'org/repo',
               'issue_id': 'org_repo-1', 'before_fix_sha': 'b' * 40,
               'id': 'org/repo#org_repo-1@' + 'b' * 40}
        prior = {'src/A.java': 1.5, 'src/B.java': 0.0}

        class FakeScorer:
            def __init__(self, stage):
                self.stage = stage
                self.identity = {'files_sha256': {'model': 'pinned'}}
                self.config = {'max_tokens': 6144, 'batch_size': 4}

            def score(self, _query, values):
                scores = {'class A {}': 1.0, 'class B {}': 2.0}
                return [{'score': scores.get(value, 3.0 if 'src/A.java' in value else 4.0),
                         'probability': .5, 'input_tokens': 100} for value in values]

        pipeline = SimpleNamespace(
            variant='full_distilled', seed=20261203,
            verification={'manifest_sha256': 'bundle'},
            scorers={'max': FakeScorer('max'), 'joint': FakeScorer('joint')},
            adapter_hashes={'max': 'max-adapter', 'joint': 'joint-adapter'},
            packet_builder=frozen.canonical_packets)
        record = adapted_score(pipeline, frozen, inp, prior)
        self.assertEqual(record['orders']['Max'], ['src/B.java', 'src/A.java'])
        self.assertEqual(record['orders']['C'], ['src/A.java', 'src/B.java'])
        self.assertEqual(record['joint_counts'], {'reused': 0, 'fresh': 2})
        self.assertTrue(all(value['scoring_mode'] == 'fresh_joint'
                            for value in record['joint_scores']))
        item = {'position': 1, 'dataset_row': 0, 'repository': 'org/repo',
                'issue_id': 'org_repo-1', 'before_fix_sha': 'b' * 40,
                'input_sha256': 'input-sha', 'prior_sha256': 'prior-sha'}
        record.update(input_file_sha256='input-sha', prior_file_sha256='prior-sha')
        audited = audit_prediction(record, item, inp, prior, 20261203,
            {'model_files_sha256': {'model': 'pinned'},
             'adapter_sha256': {'max': 'max-adapter', 'joint': 'joint-adapter'}},
            6144, ['src/A.java'])
        self.assertEqual(audited['ranking'], ['src/A.java', 'src/B.java'])
        self.assertEqual(audited['metrics']['Top1'], 1)


if __name__ == '__main__':
    unittest.main()
