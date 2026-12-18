import unittest

from bug_localization.current_b import rank_current_b
from scripts.analysis.compare_ab_normalization import CLIP, PLAIN, compare


def ranking(paths):
    return [dict(file_path=p, rank=i, score=float(len(paths)-i)) for i, p in enumerate(paths, 1)]


class Normalization(unittest.TestCase):
    def replay(self, paths):
        a = b = ranking(paths)
        symbols = dict.fromkeys(paths, ())
        reference = rank_current_b(a, b, '', symbols)
        result = compare(a, b, '', symbols, reference)
        self.assertEqual(result[CLIP], reference)
        self.assertEqual(result[PLAIN]['B'], reference['B'])
        return result

    def test_refilled_tail_uses_original_cutoff_only_for_clip(self):
        paths = ['tests/a.py', 'tests/b.py'] + [f'f{i}.py' for i in range(50)]
        result = self.replay(paths)
        self.assertEqual(result[CLIP]['prior']['f48.py'], 0.)
        self.assertAlmostEqual(result[PLAIN]['prior']['f48.py'], .5 / 49)
        self.assertEqual(result[PLAIN]['prior']['f49.py'], 0.)

    def test_fallback_and_empty_eligible_pool(self):
        tests = [f'tests/t{i}.py' for i in range(50)]
        for tail in ([], ['only.py'], ['x.py', 'y.py', 'z.py']):
            result = self.replay(tests + tail)
            self.assertEqual(result[CLIP], result[PLAIN])

    def test_unchanged_pool_without_filtering(self):
        result = self.replay(['a.py', 'b.py', 'c.py'])
        self.assertEqual(result[CLIP], result[PLAIN])
