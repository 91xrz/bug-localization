"""Load archived scorers and reproduce real train/dev/test prediction fixtures."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def run(bundle, output, seed, include_original):
    if output.exists() or output.resolve().is_relative_to(bundle):
        raise ValueError('Use a new verification output outside the bundle')
    output.mkdir(parents=True)
    sys.path.insert(0, str(bundle / 'code/scripts/experiments'))
    from run_frozen_distilled_baseline import FrozenDistilledPipeline, sha256_file
    import torch
    torch.set_num_threads(4)
    started = time.time()
    fixtures = []
    for split in ('train', 'validation', 'test'):
        rows = read(bundle / 'splits' / (split + '.json'))
        fixtures.append((split, next(row for row in rows if row['status'] == 'ok')))
        if split == 'test':
            fixtures.extend((split, row) for row in rows if row['status'] != 'ok')
    checks = []
    variants = ['full_distilled', 'max_only'] + (['original_0p6b'] if include_original else [])
    for variant in variants:
        chosen_seed = None if variant == 'original_0p6b' else seed
        pipeline = FrozenDistilledPipeline(bundle, variant, chosen_seed)
        key = variant if chosen_seed is None else f'{variant}/seed{seed}'
        for split, row in fixtures:
            position = row['position']
            inp, prior = read(bundle / row['input_file']), read(bundle / row['prior_file'])
            result = pipeline.score(inp, prior)
            expected = read(bundle / f'predictions/{key}/{split}/cases/{position:04d}.json')
            max_source = (bundle / f'predictions/max_only/seed{seed}/{split}/cases/{position:04d}.json'
                          if variant == 'full_distilled' else bundle / f'predictions/{key}/{split}/cases/{position:04d}.json')
            chunk_source = read(max_source)
            chunks = lambda values: {v['chunk_id']: (v['score'], v['input_tokens']) for v in values}
            # Historical original-model cache rows preserve raw scores and
            # packet hashes but do not always record the input token count.
            joints = lambda values: {v['file_path']: (v['score'], v['packet_sha256']) for v in values}
            old_joint, new_joint = joints(expected['joint_scores']), joints(result['joint_scores'])
            new_tokens = {v['file_path']: v['input_tokens'] for v in result['joint_scores']}
            known_tokens = {v['file_path']: v['input_tokens'] for v in expected['joint_scores'] if 'input_tokens' in v}
            count = len(expected['joint_scores'])
            expected_counts = {'fresh': count, 'reused': 0} if variant == 'full_distilled' else {'fresh': 0, 'reused': count}
            check = {'variant': variant, 'seed': chosen_seed, 'split': split, 'position': position,
                     'id': row['id'], 'status': row['status'],
                     'chunk_scores_identical': chunks(result['chunk_scores']) == chunks(chunk_source['chunk_scores']),
                     'max_scores_identical': result['max_scores'] == expected['max_scores'],
                     'joint_scores_identical': new_joint == old_joint,
                     'recorded_joint_token_counts': len(known_tokens),
                     'recorded_joint_token_counts_identical': all(new_tokens.get(p) == n for p, n in known_tokens.items()),
                     'joint_counts': result.get('joint_counts'),
                     'joint_execution_policy_correct': result.get('joint_counts') == expected_counts,
                     'orders_identical': result['orders'] == expected['orders'],
                     'joint_max_abs_difference': max((abs(new_joint[p][0] - old_joint[p][0]) for p in new_joint if p in old_joint), default=0.)}
            save(output / f'{variant}_{split}_{position:04d}.json', result)
            checks.append(check)
            passed = all(check[k] for k in ('chunk_scores_identical', 'max_scores_identical', 'joint_scores_identical',
                                          'recorded_joint_token_counts_identical', 'joint_execution_policy_correct', 'orders_identical'))
            save(output / 'verification.json', {'status': 'running' if passed else 'failed', 'checks': checks,
                 'bundle_manifest_sha256': sha256_file(bundle / 'manifest.json'), 'started_unix': started})
            if not passed:
                raise ValueError('Archived model fixture differs: ' + json.dumps(check))
            print(f'PASS {variant} seed{chosen_seed} {split} position{position}', flush=True)
        del pipeline
        gc.collect()
        torch.cuda.empty_cache()
    result = {'status': 'passed', 'checks': checks, 'started_unix': started, 'finished_unix': time.time(),
              'bundle_manifest_sha256': sha256_file(bundle / 'manifest.json'),
              'verifier_sha256': sha256_file(Path(__file__))}
    save(output / 'verification.json', result)
    print(json.dumps({'status': 'passed', 'fixtures': len(checks), 'seconds': time.time() - started}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, choices=(20261203, 20261204), required=True)
    parser.add_argument('--include-original', action='store_true')
    args = parser.parse_args()
    run(args.bundle.resolve(), args.output.resolve(), args.seed, args.include_original)
