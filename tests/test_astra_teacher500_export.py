from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis'))
from export_astra_teacher500 import inverse_ranks, manual


class AstraTeacherExportTests(unittest.TestCase):
    def test_teacher_targets_align_to_original_head(self):
        self.assertEqual(inverse_ranks(['c.py', 'a.py', 'b.py'], ['b.py', 'c.py', 'a.py']), [1, 2, 0])

    def test_invalid_permutations_cannot_become_teacher_labels(self):
        for rank in (['a.py', 'a.py'], ['a.py'], ['a.py', 'outside.py']):
            with self.subTest(rank=rank), self.assertRaises(ValueError):
                inverse_ranks(['a.py', 'b.py'], rank)

    def test_missing_gold_stays_in_AP_denominator(self):
        self.assertEqual(manual(['a.py', 'b.py'], ['a.py', 'absent.py'])['MAP@10'], .5)
        self.assertEqual(manual([], ['a.py'])['Top-1'], 0)


if __name__ == '__main__':
    unittest.main()
