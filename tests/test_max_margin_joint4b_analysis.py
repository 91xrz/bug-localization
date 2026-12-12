import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
import analyze_max_margin_joint4b as analysis


def example():
    paths = [f'f{i}.py' for i in range(12)]
    docs = [{'chunk_id': f'{i:02}a', 'file_path': p, 'embedding_text': 'first ' + p}
            for i, p in enumerate(paths)]
    docs += [{'chunk_id': f'{i:02}b', 'file_path': p, 'embedding_text': 'second ' + p}
             for i, p in enumerate(paths)]
    packets = [{'file_path': p, 'chunk_ids': [f'{i:02}a', f'{i:02}b'],
                'document': f'File: {p}\n\n[Code fragment 1]\nfirst {p}\n\n[Code fragment 2]\nsecond {p}'}
               for i, p in enumerate(paths)]
    row = {'id': 'project#1@before', 'position': 1, 'dataset_row': 0,
           'repository': 'project', 'issue_id': 1, 'before_fix_sha': 'before',
           'status': 'ok', 'hard': True, 'gold': ['f1.py', 'outside.py'],
           'paths': paths, 'prior': dict.fromkeys(paths, 0.), 'input_sha256': 'frozen-input'}
    inp = {'new_order': paths, 'documents': docs, 'packets': packets, 'query': 'bug report'}
    hashes = analysis.packet_hashes(inp)
    z = {p: 12. - i for i, p in enumerate(paths)}
    chunks = [{**{k: d[k] for k in ('chunk_id', 'file_path')},
               'score': z[d['file_path']] if d['chunk_id'].endswith('a') else -10.,
               'input_tokens': 32} for d in docs]
    case = {k: row[k] for k in analysis.IDENTITY}
    case.update(row_sha256=analysis.digest(row), input_sha256=row['input_sha256'],
                manifest_sha256='content-manifest-digest', prior=row['prior'],
                chunk_scores=chunks, max_scores=z,
                joint_scores=[{'file_path': p, 'score': 0., 'packet_sha256': hashes[p]} for p in paths[:10]],
                orders={'Max': paths, 'C': paths},
                metrics={k: analysis.metrics(paths, row['gold']) for k in ('Max', 'C')})
    return row, inp, case, hashes


class Joint4BAnalysisTests(unittest.TestCase):
    def test_swap_changes_only_head_order_and_retains_all_gold_denominator(self):
        row, inp, case, hashes = example()
        maximum, z, old, values = analysis.reconstruct_source(case, row, inp, 'content-manifest-digest', hashes)
        teacher = dict.fromkeys(maximum[:10], 0.)
        teacher['f1.py'] = 20.
        new = analysis.fused_order(maximum, z, teacher, row['prior'])
        self.assertEqual(maximum, row['paths'])
        self.assertEqual(old, maximum)
        self.assertEqual(new[0], 'f1.py')
        self.assertEqual(new[10:], maximum[10:])
        self.assertEqual(set(new[:10]), set(maximum[:10]))
        self.assertEqual(values['C_0.6B']['MAP@10'], .25)
        self.assertEqual(analysis.metrics(new, row['gold'])['MAP@10'], .5)
        self.assertEqual(analysis.metrics(new, row['gold'])['Recall@10'], .5)
        self.assertEqual(analysis.metrics(new, row['gold'])['Top10'], values['Max']['Top10'])

    def test_equal_fusion_values_keep_existing_Max_tie_order(self):
        row, _, case, _ = example()
        u = dict.fromkeys(row['paths'][:10], 0.)
        u['f1.py'] = 3.  # .75*11 + .25*3 == .75*12.
        self.assertEqual(analysis.fused_order(row['paths'], case['max_scores'], u, row['prior'])[:2],
                         ['f0.py', 'f1.py'])

    def test_teacher_scores_cannot_change_top10_membership(self):
        row, _, case, _ = example()
        u = dict.fromkeys(row['paths'][:10], 0.)
        u['f11.py'] = 1000.
        with self.assertRaisesRegex(ValueError, 'exactly the fixed Max head'):
            analysis.fused_order(row['paths'], case['max_scores'], u, row['prior'])
        del u['f11.py']
        del u['f0.py']
        with self.assertRaises(ValueError):
            analysis.fused_order(row['paths'], case['max_scores'], u, row['prior'])

    def test_raw_nonfinite_joint_score_is_rejected(self):
        row, _, case, _ = example()
        u = dict.fromkeys(row['paths'][:10], 0.)
        u['f0.py'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            analysis.fused_order(row['paths'], case['max_scores'], u, row['prior'])

    def test_source_input_manifest_and_Max_integrity_are_independently_checked(self):
        row, inp, case, hashes = example()
        variants = []
        changed = copy.deepcopy(case)
        changed['manifest_sha256'] = 'file-hash-is-not-content-digest'
        variants.append(changed)
        changed = copy.deepcopy(case)
        changed['max_scores']['f0.py'] += 1.
        variants.append(changed)
        changed = copy.deepcopy(case)
        changed['chunk_scores'].pop()
        variants.append(changed)
        changed = copy.deepcopy(case)
        changed['metrics']['C']['MAP@10'] = .5
        variants.append(changed)
        for changed in variants:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                analysis.reconstruct_source(changed, row, inp, 'content-manifest-digest', hashes)

    def test_packet_reconstruction_detects_text_or_chunk_inventory_changes(self):
        _, inp, _, _ = example()
        changed = copy.deepcopy(inp)
        changed['packets'][0]['document'] += 'extra code'
        with self.assertRaisesRegex(ValueError, 'packets differ'):
            analysis.packet_hashes(changed)
        changed = copy.deepcopy(inp)
        changed['documents'].append(changed['documents'][0])
        with self.assertRaisesRegex(ValueError, 'Duplicate selected chunk'):
            analysis.packet_hashes(changed)

    def test_report_and_seed_means_and_paired_changes_do_not_ensemble(self):
        records = []
        for i in range(3):
            current = ['g', 'w'] if i == 0 else ['w', 'g']
            records.append({'id': str(i), 'hard': i == 0, 'models': {}})
            for model in analysis.MODELS:
                new = ['g', 'w'] if model == analysis.MODELS[0] or i == 1 else ['w', 'g']
                records[-1]['models'][model] = {'metrics': {
                    'Max': analysis.metrics(current, ['g']),
                    'C_0.6B': analysis.metrics(current, ['g']),
                    'C_4B': analysis.metrics(new, ['g'])}}
        summary = analysis.summarize_cases(records)
        a, b, mean = [summary['models'][m] for m in (*analysis.MODELS, 'seed_mean')]
        self.assertEqual(a['paired_Top1']['corrected'], 2)
        self.assertEqual(a['paired_Top1']['regressed'], 0)
        self.assertEqual(b['paired_Top1']['corrected'], 1)
        self.assertEqual(b['paired_Top1']['regressed'], 1)
        self.assertAlmostEqual(mean['methods']['C_4B']['Top1'], 2 / 3)
        self.assertAlmostEqual(mean['delta']['Top1'], 1 / 3)
        self.assertEqual(mean['paired_Top1']['net_mean'], 1)
        self.assertEqual(summary['hard'], 1)
        self.assertEqual(summary['ordinary'], 2)

    def test_teacher_identity_ignores_device_but_not_weights_or_prompt(self):
        a = {'files_sha256': {'model': 'weight-a'}, 'torch': 'v', 'transformers': 'v',
             'dtype': 'bf16', 'score': 'logit(yes) - logit(no)', 'prompt_prefix': 'prefix',
             'prompt_suffix': 'suffix', 'device': 'cuda:0'}
        b = {**a, 'device': 'cuda:1', 'path': '/other/local/path'}
        self.assertEqual(analysis.normalized_teacher_identity(a), analysis.normalized_teacher_identity(b))
        b['files_sha256'] = {'model': 'weight-b'}
        self.assertNotEqual(analysis.normalized_teacher_identity(a), analysis.normalized_teacher_identity(b))

    def test_manifest_file_hash_and_content_digest_are_distinct_contracts(self):
        manifest = {'label': 'selected', 'student_sha256': 'student'}
        formatted = json.dumps(manifest, indent=2).encode()
        self.assertNotEqual(hashlib.sha256(formatted).hexdigest(), analysis.digest(manifest))


if __name__ == '__main__':
    unittest.main()
