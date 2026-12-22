"""Focused checks for the independent, frozen-candidate GHRB comparison."""
from unittest import TestCase
from unittest.mock import patch

from hyrer.single import ghrb_queue
from hyrer.single.ghrb_verify import METHODS, scores


class JavaSupplementTests(TestCase):
    def test_only_requested_additions_against_original_checkpoint(self):
        plan = ghrb_queue.PLAN
        self.assertEqual(ghrb_queue.EXTRA, ('0.6B', 'E1-20261203', '4B'))
        self.assertEqual((plan['reference'], plan['epoch']), ('E5-20261203', 3))
        comparisons = set(map(tuple, plan['contrasts']))
        self.assertEqual(len(comparisons), 5)
        self.assertIn(('Full', '0.6B'), comparisons)
        self.assertNotIn(('Full', 'A'), comparisons)
        self.assertTrue(all(a in METHODS and b in METHODS and a != b for a, b in comparisons))
        with patch.dict(plan, {'epoch': 2}), self.assertRaisesRegex(ValueError, 'Unregistered'):
            ghrb_queue.preflight()

    def test_same_pool_retains_missed_labels(self):
        paths = [f'{i}.java' for i in range(12)]
        order = list(range(1, 13))
        hits, cells = scores(order, paths, {'0.java','2.java','10.java','unindexed.xml'})
        self.assertEqual(hits, [1,3,11])
        self.assertAlmostEqual(cells['MAP@10'], (1+2/3)/4)
        self.assertEqual((cells['Recall@10'],cells['Recall@50']), (.5,.75))
        self.assertEqual(cells['Top1'], 1)
        empty, missed = scores(order, paths, {'unindexed.xml'})
        self.assertFalse(empty)
        self.assertFalse(any(missed.values()))

    def test_changed_pool_rejected(self):
        for order in ([1], [1,1], [0,1], [1,3]):
            with self.assertRaises(ValueError):
                scores(order, ['A.java','B.java'], {'A.java'})

    def test_does_not_load_model_while_memory_or_card_is_busy(self):
        for model, ram in [('0.6B', 6), ('4B', 13)]:
            samples = [f'MemAvailable: {n*2**20} kB' for n in [0, ram, ram]]
            with patch.object(ghrb_queue.Path,'read_text',side_effect=samples), \
                 patch.object(ghrb_queue.subprocess,'check_output',side_effect=['4096, 95','12, 0']) as gpu, \
                 patch.object(ghrb_queue,'sleep') as wait, patch('builtins.print'):
                ghrb_queue.wait_for_resources(model, 1)
            self.assertEqual(gpu.call_count, 2)
            self.assertEqual(wait.call_count, 2)

    def test_resume_skips_completed_models(self):
        with patch.object(ghrb_queue,'preflight'), patch.object(ghrb_queue.Path,'exists',return_value=True), \
             patch.object(ghrb_queue,'wait_for_resources') as wait, patch('builtins.print'):
            ghrb_queue.run(1)
            wait.assert_not_called()
