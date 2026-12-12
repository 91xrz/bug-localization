"""Leakage, quota and raw-target invariants for the Max-margin experiment."""
from collections import Counter
import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.max_margin_data import (duplicate_groups, margin_pairs,
                                             stratified_group_split, text_digest)


def split_fixture():
    rows = []
    for project in ('project/a', 'project/b'):
        for i in range(18):
            pos = len(rows) + 1
            rows.append({'id': f'{project}#{i}@commit', 'position': pos,
                         'repository': project, 'issue_id': i, 'hard': i < 6,
                         'body_normalized_sha256': text_digest(f'body {project} {i}'),
                         'query_normalized_sha256': text_digest(f'query {project} {i}')})
    rows[6]['body_normalized_sha256'] = rows[0]['body_normalized_sha256']
    rows[7]['query_normalized_sha256'] = rows[6]['query_normalized_sha256']
    rows[35]['force_test'] = True
    rows[2]['exclude_train'] = True
    return rows


def pair_fixture(hard=False):
    paths = [f'file{i:02d}.py' for i in range(20)]
    # A reversed teacher order gives many genuine negative margins in AB order.
    scores = {p: i * .3125 - 4. for i, p in enumerate(paths)}
    return {'id': 'project#1@commit', 'paths': paths, 'base_order': list(paths),
            'teacher_order': list(reversed(paths)), 'teacher_scores': scores,
            'gold': [paths[-1]], 'hard': hard}


class MaxMarginDataTests(unittest.TestCase):
    def test_normalization_and_transitive_duplicates_never_cross_splits(self):
        self.assertEqual(text_digest(' Ｆoo\n BAR '), text_digest('foo bar'))
        self.assertIsNone(text_digest(' \n '))
        rows = split_fixture()
        groups = duplicate_groups(rows)
        self.assertIn([0, 6, 7], groups)
        quotas = {'train': {'hard': 3, 'ordinary': 7}, 'validation': {'hard': 3, 'ordinary': 5}}
        splits, _ = stratified_group_split(rows, groups, quotas, seed=17)
        membership = {i: split for split, indices in splits.items() for i in indices}
        for group in groups:
            self.assertEqual(len({membership[i] for i in group}), 1)
        self.assertEqual(membership[35], 'test')
        self.assertNotEqual(membership[2], 'train')
        self.assertEqual(sorted(membership), list(range(len(rows))))
        for split, requested in quotas.items():
            self.assertEqual(sum(rows[i]['hard'] for i in splits[split]), requested['hard'])
            self.assertEqual(sum(not rows[i]['hard'] for i in splits[split]), requested['ordinary'])
        again, _ = stratified_group_split(rows, groups, quotas, seed=17)
        self.assertEqual(splits, again)

    def test_identity_groups_versions_even_when_text_differs(self):
        rows = split_fixture()
        rows[1]['issue_id'] = rows[0]['issue_id']
        groups = duplicate_groups(rows)
        self.assertTrue(any({0, 1, 6, 7} <= set(group) for group in groups))

    def test_exclusion_applies_to_the_whole_duplicate_group(self):
        rows = split_fixture()
        rows[0]['exclude_train'] = True
        quotas = {'train': {'hard': 4, 'ordinary': 8}, 'validation': {'hard': 2, 'ordinary': 4}}
        splits, _ = stratified_group_split(rows, duplicate_groups(rows), quotas, seed=19)
        self.assertFalse({0, 6, 7} & set(splits['train']))
        self.assertNotIn(35, splits['validation'])

    def test_impossible_quota_fails_instead_of_dropping_or_duplicating_reports(self):
        rows = split_fixture()
        with self.assertRaisesRegex(ValueError, 'quota exceeds'):
            stratified_group_split(rows, duplicate_groups(rows),
                                   {'train': {'hard': 20, 'ordinary': 0},
                                    'validation': {'hard': 0, 'ordinary': 0}})

    def test_hard_anchor_and_all_targets_use_exact_cached_file_margins(self):
        row = pair_fixture(hard=True)
        pairs = margin_pairs(row)
        self.assertEqual(len(pairs), 12)
        self.assertEqual(len({frozenset((p['left'], p['right'])) for p in pairs}), 12)
        anchor = pairs[0]
        self.assertEqual((anchor['left'], anchor['right'], anchor['kind']),
                         (row['teacher_order'][0], row['base_order'][0], 'hard_rescue'))
        self.assertGreater(anchor['target'], 0.)
        for pair in pairs:
            self.assertEqual(pair['target'], row['teacher_scores'][pair['left']] - row['teacher_scores'][pair['right']])
        self.assertTrue(any(p['target'] < 0 for p in pairs))
        self.assertEqual(Counter(p['kind'] for p in pairs)['top10_boundary'], 4)

    def test_ordinary_reports_keep_ties_and_do_not_use_gold_to_filter_pairs(self):
        row = pair_fixture()
        row['teacher_scores'] = dict.fromkeys(row['paths'], 2.75)
        row['teacher_order'] = list(row['paths'])
        row['gold'] = ['not_in_candidate_pool.py']
        first = margin_pairs(row)
        self.assertEqual(len(first), 12)
        self.assertTrue(all(p['target'] == 0. for p in first))
        changed = copy.deepcopy(row)
        changed['gold'] = row['paths'][:4]
        self.assertEqual(first, margin_pairs(changed))

    def test_zero_margin_hard_anchor_cannot_silently_enter_training(self):
        row = pair_fixture(hard=True)
        row['teacher_scores'][row['base_order'][0]] = row['teacher_scores'][row['teacher_order'][0]]
        with self.assertRaisesRegex(ValueError, 'strictly positive'):
            margin_pairs(row)


if __name__ == '__main__':
    unittest.main()
