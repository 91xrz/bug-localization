import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/experiments'))
from collect_pointwise_teacher import collect, read, save
from bug_localization.pointwise_teacher import TeacherIdentityError, validate
from bug_localization.responses_reranking import APITransportError


CFG = {'teacher_model': 'test-model', 'reasoning_effort': 'high', 'max_output_tokens': 8192,
       'concurrency': 1, 'max_api_attempts': 12, 'request_timeout_seconds': 600}


def response(score=75, rationale='Matches a local code mechanism.'):
    return {'status': 'completed', 'model': 'test-model', 'usage': {'input_tokens': 12},
            'output_text': json.dumps({'score': score, 'rationale': rationale})}


class FakeClient:
    identity = {'provider_name': 'mock'}

    def __init__(self, sequence=()):
        self.sent, self.sequence = [], list(sequence)

    def complete(self, payload, timeout):
        self.sent.append(payload)
        item = self.sequence.pop(0) if self.sequence else response()
        if isinstance(item, Exception):
            raise item
        return item, {'http_status': 200}


class PointwiseTeacherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rows = [{'id': 'ID_PRIVATE', 'position': 123, 'repository': 'REPO_PRIVATE',
                      'split': 'train', 'gold': 'GOLD_PRIVATE',
                      'files': [{'index': i, 'path': f'p{i}.py', 'query': 'REPORT',
                                 'document': f'p{i}.py PRIVATE_CODE_{i}!',
                                 'teacher_rank': 'RANK_PRIVATE'} for i in range(10)]}]
        save(self.root / 'protocol.json', {'config': CFG})
        save(self.root / 'data/teacher_inputs.json', self.rows)

    def test_no_leak_smoke_cache_and_alignment(self):
        client = FakeClient()
        partial = collect(self.root, 2, client)
        self.assertEqual((partial['attempts'], partial['scored_files'], partial['records']), (2, 2, []))
        for i, p in enumerate(client.sent):
            text = json.dumps(p)
            self.assertNotIn('ID_PRIVATE', text)
            self.assertNotIn('REPO_PRIVATE', text)
            self.assertNotIn('GOLD_PRIVATE', text)
            self.assertNotIn('RANK_PRIVATE', text)
            self.assertEqual(text.count('PRIVATE_CODE_'), 1)
            self.assertIn(f'PRIVATE_CODE_{i}!', text)
        complete = collect(self.root, None, client)
        self.assertTrue(complete['complete'])
        self.assertEqual(complete['usage']['input_tokens'], 120)
        self.assertEqual(complete['records'][0]['scores'], [75] * 10)
        self.assertEqual(complete['records'][0]['head'], [f'p{i}.py' for i in range(10)])
        self.assertEqual(collect(self.root, None, client), complete)
        self.assertEqual(len(client.sent), 10)
        self.rows[0]['files'][0]['document'] = 'changed'
        save(self.root / 'data/teacher_inputs.json', self.rows)
        with self.assertRaisesRegex(ValueError, 'changed'):
            collect(self.root, None, client)
        self.assertEqual(len(client.sent), 10)

    def test_score_bounds_and_identity(self):
        for v in (True, -1, 101, 0.5, '50'):
            with self.subTest(score=v), self.assertRaises(ValueError):
                validate(response(v), 'test-model')
        for s in (0, 100):
            self.assertEqual(validate(response(s), 'test-model')['score'], s)
        for rationale in ('', 'x' * 401):
            with self.subTest(rationale=rationale), self.assertRaises(ValueError):
                validate(response(rationale=rationale), 'test-model')
        with self.assertRaises(TeacherIdentityError):
            validate(response() | {'model': 'other-model'}, 'test-model')

    def test_retry_counted_and_per_item_limit_across_restarts(self):
        client = FakeClient([APITransportError('rate limit', 429)] * 5)
        self.assertEqual(collect(self.root, 1, client, sleep=lambda _: None)['attempts'], 1)
        res = collect(self.root, None, client, sleep=lambda _: None)
        self.assertEqual((res['attempts'], len(res['failures'])), (3, 1))
        self.assertEqual(collect(self.root, None, client)['attempts'], 3)
        self.assertEqual(len(client.sent), 3)

    def test_quota_stops_and_counts_towards_budget(self):
        client = FakeClient([APITransportError('insufficient_quota', 429)])
        res = collect(self.root, None, client)
        self.assertEqual(res['attempts'], 1)
        self.assertEqual(res['failures'][0]['last_status'], 'fatal')
        self.assertFalse(res['complete'])

    def test_cache_detects_modified_response(self):
        client = FakeClient()
        collect(self.root, 1, client)
        path = next((self.root / 'teacher_calls').rglob('attempt_01.json'))
        altered = read(path)
        altered['response'] = response(5)
        save(path, altered)
        with self.assertRaisesRegex(ValueError, 'digest changed'):
            collect(self.root, 1, client)
        self.assertEqual(len(client.sent), 1)

    def test_interrupted_unknown_call_is_never_resent(self):
        client = FakeClient()
        collect(self.root, 1, client)
        path = next((self.root / 'teacher_calls').rglob('attempt_01.json'))
        original = read(path)
        save(path, {k: original[k] for k in ('payload_sha256', 'started_at', 'attempt')} | {'status': 'started'})
        res = collect(self.root, None, client)
        self.assertEqual(len(client.sent), 1)
        self.assertIn('operator_review', res['failures'][0]['last_status'])
        self.assertEqual(read(self.root / 'teacher_status.json')['stage'], 'blocked')

    def test_frozen_file_and_provider_checked_before_first_call(self):
        client = FakeClient()
        for key, value, pattern in (
                ('provider', {'provider_name': 'another'}, 'provider differs'),
                ('files_sha256', {'data/teacher_inputs.json': '0' * 64}, 'protocol file differs')):
            with self.subTest(key=key):
                save(self.root / 'protocol.json', {'config': CFG, key: value})
                with self.assertRaisesRegex(ValueError, pattern):
                    collect(self.root, None, client)
        self.assertFalse(client.sent)


if __name__ == '__main__':
    unittest.main()
