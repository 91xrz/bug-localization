import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bug_localization.responses_reranking import ConfiguredResponsesClient, ranking_payload, validate_ranking


class ResponsesRerankingTests(unittest.TestCase):
    def test_payload_contains_only_report_and_requested_code(self):
        evidence = {'b.py': [{'text': 'code b', 'score': 999, 'gold': True}], 'a.py': [{'text': 'code a'}]}
        a = ranking_payload('instruction', 'report', ['b.py', 'a.py'], evidence, 'gpt-6-astra')
        other = copy.deepcopy(evidence)
        del other['b.py'][0]['score']
        del other['b.py'][0]['gold']
        self.assertEqual(a, ranking_payload('instruction', 'report', ['a.py', 'b.py'], other, 'gpt-6-astra'))
        self.assertNotIn('999', str(a))
        self.assertNotIn('previous_response_id', a)
        self.assertFalse(a['store'])

    def test_model_identity_and_exact_permutation_are_required(self):
        r = {'status': 'completed', 'model': 'gpt-6-astra', 'output_text': '{"reasoning":"brief","ranked_files":["b.py","a.py"]}'}
        self.assertEqual(validate_ranking(r, ['a.py', 'b.py'], 'gpt-6-astra')[0], ['b.py', 'a.py'])
        with self.assertRaisesRegex(RuntimeError, 'identity'):
            validate_ranking({**r, 'model': 'other-model'}, ['a.py', 'b.py'], 'gpt-6-astra')
        with self.assertRaisesRegex(ValueError, 'exact candidate permutation'):
            validate_ranking({**r, 'output_text': '{"reasoning":"x","ranked_files":["a.py","a.py"]}'}, ['a.py', 'b.py'], 'gpt-6-astra')
        with self.assertRaisesRegex(ValueError, 'did not complete'):
            validate_ranking({**r, 'status': 'incomplete'}, ['a.py', 'b.py'], 'gpt-6-astra')

    def test_error_redaction_does_not_expose_provider_credentials(self):
        client = object.__new__(ConfiguredResponsesClient)
        client._secrets = ['example-private-token-123', 'example-actor-value-456']
        text = client.redact('Authorization: Bearer example-private-token-123; actor=example-actor-value-456')
        self.assertNotIn('example-private-token-123', text)
        self.assertNotIn('example-actor-value-456', text)
        self.assertIn('[REDACTED]', text)


if __name__ == '__main__':
    unittest.main()
