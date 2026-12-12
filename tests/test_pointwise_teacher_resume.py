from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/experiments'))
from collect_pointwise_teacher import collect, read, save
from resume_pointwise_teacher import POLICY, cannot_retry, resume
from test_pointwise_teacher import CFG, FakeClient, response
from bug_localization.responses_reranking import APITransportError


class ResumeTests(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.out = Path(t.name)
        rows = [{'id': 'x', 'position': 1, 'repository': 'p', 'split': 'train', 'files': [
            {'index': i, 'path': f'p{i}', 'query': 'report', 'document': f'evidence {i}'} for i in range(10)]}]
        save(self.out / 'data/teacher_inputs.json', rows)
        save(self.out / 'protocol.json', {'config': dict(CFG, max_api_attempts=20)})
        self.client = FakeClient([response(), *[APITransportError('rpm overflow', 429)] * 3])
        collect(self.out, None, self.client, sleep=lambda t: None)
        self.faster = patch.dict(POLICY, initial_interval_s=.003, max_interval_s=.04, cooldown_after_429_s=.04)
        self.faster.start()
        self.addCleanup(self.faster.stop)

    def test_pacing_keeps_old_results_and_budget_across_restart(self):
        times = []
        class Timed(FakeClient):
            def complete(self, payload, timeout):
                times.append(time.monotonic())
                return super().complete(payload, timeout)
        client = Timed([APITransportError('rpm overflow', 429)])
        old = (self.out / 'teacher_manifest.json').read_bytes()
        partial = resume(self.out, 2, client)
        self.assertEqual(partial['attempts'], 6)
        self.assertGreaterEqual(times[1] - times[0], .039)
        final = resume(self.out, None, client)
        self.assertEqual((final['attempts'], final['scored_files']), (14, 10))
        self.assertEqual(final['records'][0]['scores'], [75] * 10)
        self.assertEqual(final, resume(self.out, None, client))
        self.assertEqual(old, (self.out / 'teacher_manifest.json').read_bytes())
        self.assertEqual(read(self.out / 'teacher_scheduler_amendment.json')['attempts_at_amendment'], 4)
        self.assertEqual(read(self.out / 'teacher_status.json')['stage'], 'complete')

    def test_started_never_resent(self):
        p = self.out / 'teacher_calls/0001/01/attempt_03.json'
        a = read(p)
        save(p, {k: a[k] for k in ('attempt', 'payload_sha256', 'started_at')} | {'status': 'started'})
        r = resume(self.out, None, self.client)
        self.assertFalse(r['complete'])
        self.assertIn('operator_review', r['failures'][0]['last_status'])
        self.assertEqual(len(self.client.sent), 4)

    def test_transient_cap_and_429_cap(self):
        rate = {'status': 'retryable', 'http_status': 429, 'error': 'rpm overflow'}
        temporary = dict(rate, http_status=503, error='unavailable')
        self.assertIsNone(cannot_retry([rate] * 7))
        self.assertEqual(cannot_retry([rate] * 8), 'per_file_attempt_limit')
        self.assertEqual(cannot_retry([temporary, rate, temporary, temporary]), 'non_429_attempt_limit')
        self.assertEqual(cannot_retry([dict(rate, error='insufficient_quota')]), 'nonretryable_or_unknown_failure')
        self.assertEqual(cannot_retry([dict(temporary, http_status=None)]), 'nonretryable_or_unknown_failure')


if __name__ == '__main__':
    unittest.main()
