import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/experiments'))
from run_ab_newc_8b500 import inference_inputs


class NewBaseline8BInputsTests(unittest.TestCase):
    def setUp(self):
        self.order = [f'{i:02d}.py' for i in range(12)]
        self.docs = [{'chunk_id': p, 'file_path': p, 'embedding_text': 'source ' + p} for p in self.order]
        self.ids = {p: [p] for p in self.order}

    def test_model_receives_selected_code_but_no_scores_or_labels(self):
        expected = inference_inputs('full report', self.order, self.docs, self.ids)
        polluted = copy.deepcopy(self.docs)
        for row in polluted:
            row.update(score=999, gold=['secret.py'], probability=1, patch='secret change')
        self.assertEqual(inference_inputs('full report', self.order, polluted, self.ids), expected)
        self.assertEqual(expected['candidates'], self.order[:10])
        self.assertEqual(expected['tail'], self.order[10:])
        self.assertEqual(expected['query'], 'full report')
        self.assertNotIn('secret', str(expected))

    def test_file_chunk_mismatch_is_integrity_failure(self):
        self.docs[0]['file_path'] = 'other.py'
        with self.assertRaisesRegex(ValueError, 'another file'):
            inference_inputs('report', self.order, self.docs, self.ids)

    def test_missing_or_duplicate_evidence_cannot_silently_pass(self):
        for bad in ([], [self.order[0]] * 2):
            with self.subTest(ids=bad):
                self.ids[self.order[0]] = bad
                with self.assertRaisesRegex(ValueError, 'Invalid selected evidence'):
                    inference_inputs('report', self.order, self.docs, self.ids)


if __name__ == '__main__':
    unittest.main()
