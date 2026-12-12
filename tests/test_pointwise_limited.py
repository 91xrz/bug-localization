import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/experiments'))
import train_pointwise_limited as limited


class LimitedTeacherMaskTest(unittest.TestCase):
    def setUp(self):
        self.rows = [{'id': str(i), 'head': ['a', 'b'], 'teacher_ranks': [1, 0], 'teacher_ok': True}
                     for i in range(50)]
        self.ids = [r['id'] for r in self.rows[:30]]
        self.scores = {i: [90, 80] for i in self.ids}
        self.protocol = {'source_protocol_sha256': 'protocol.json', 'config': {}, 'files_sha256': {},
                         'teacher_scores_sha256': 'pointwise_scores_limited.json', 'teacher_ids': self.ids,
                         'teacher_snapshot_sha256': 'teacher_training_snapshot_limited.json'}

    def read(self, path):
        return {'pointwise_scores_limited.json': self.scores, 'protocol.json': {'config': {}},
                'limited_protocol.json': self.protocol}[path.name]

    def test_identical_coverage_and_gold_only_outside(self):
        with patch.object(limited, 'read', self.read), patch.object(limited, 'sha256_file', lambda p: p.name):
            joint, a, b = limited.limited_ranks(Path('.'), self.rows, 'joint_teacher_limited')
            single, c, d = limited.limited_ranks(Path('.'), self.rows, 'pointwise_teacher_limited')
        self.assertEqual((a,b), (c,d))
        self.assertEqual({i for i,v in joint.items() if v is not None}, set(self.ids))
        self.assertEqual({i for i,v in single.items() if v is not None}, set(self.ids))
        self.assertEqual([i for i,v in joint.items() if v is None], [r['id'] for r in self.rows[30:]])
        self.assertEqual([i for i,v in single.items() if v is None], [r['id'] for r in self.rows[30:]])
        self.assertTrue(all(joint[i] == [1, 0] and single[i] == [0, 1] for i in self.ids))

    def test_disjoint_score_ids_fail_even_when_there_are_thirty(self):
        self.scores['30'] = self.scores.pop('0')
        with patch.object(limited, 'read', self.read), patch.object(limited, 'sha256_file', lambda p: p.name):
            with self.assertRaisesRegex(ValueError, 'different reports'):
                limited.limited_ranks(Path('.'), self.rows, 'pointwise_teacher_limited')


if __name__ == '__main__':
    unittest.main()
