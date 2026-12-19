"""Base reranker capacity on E5 inputs. Import only verified identical 8B evidence."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import time

import numpy as np

from prepare_shared_lora import ROOT, checked, read, require, sha
from prepare_e5_views import OUT
from score_e5_views import compute, existing, frozen, make_view, read_case
from score_shared_lora import BASE_CONFIG
from rghr_rerank import seal, sealed
from evaluate_shared_lora import replay
import run_frozen_shared_lora as base
from bug_localization.evidence_packets import file_packets
from bug_localization.sharded_reranking import ShardedLocalReranker
from e5_legacy import CAPACITY
from e5_supplement import metrics
from analyze_e5_views import publish


def inventory():
    audit = read(CAPACITY / 'analysis/independent_audit.json')
    protocol = checked(CAPACITY / 'protocol.json', audit['protocol_sha256'])
    source = CAPACITY / 'arms/8B/model.json'
    previous = read(source)
    require(audit['status'] == 'passed' and audit['reports'] == 2294
            and protocol['reranker'] == read(BASE_CONFIG)
            and previous['files_sha256'] == protocol['model_files_sha256']['8B']
            and [protocol['config'][k] for k in ('chunk_max_tokens', 'joint_max_tokens')] == [1536, 4096],
            'Old model, prompt, budgets or audit changed')
    return audit, sha(source), previous


class LargeScorer(ShardedLocalReranker):
    def score(self, query, documents):
        self.config['batch_size'] = {1536: 4, 4096: 2}[self.config['max_tokens']]
        return super().score(query, documents)


def load(previous):
    import torch
    torch.set_num_threads(4)
    torch.cuda.set_device('cuda:0')
    config = dict(read(BASE_CONFIG), model_path='models/Qwen3-Reranker-8B', device='cuda:0')
    model = LargeScorer(ROOT, config)
    require(model.identity == previous, '8B model or runtime changed')
    return model


def imported(row, inp, key, audit, model_hash):
    name = f'arms/8B/cases/{key}'
    case = checked(CAPACITY / name, audit['checkpoint_sha256'][name])
    old = checked(CAPACITY / 'inputs' / key, case['input_sha256'])
    require(case['arm'] == '8B' and case['model_identity_sha256'] == model_hash
            and case['protocol_sha256'] == audit['protocol_sha256'] and old['query'] == inp['query']
            and all(row[k] == old[k] == case[k] for k in
                    ('position', 'dataset_row', 'issue_id', 'repository', 'before_fix_sha', 'query_sha256', 'status')),
            'Unpaired 8B input')
    lookup = {d['chunk_id']: d for d in old['documents']}
    shared = {d['chunk_id'] for d in inp['documents'] if d['chunk_id'] in lookup}
    require(all(lookup[d['chunk_id']] == d for d in inp['documents'] if d['chunk_id'] in shared)
            and old['packets'] == file_packets(old['documents']), 'Changed 8B document or packet')
    chunks = {d['chunk_id']: d['score'] for d in case['chunk_scores']}
    require(chunks.keys() == lookup.keys() and len(chunks) == len(case['chunk_scores']), '8B chunk mismatch')
    u = {d['file_path']: d['score'] for d in case['joint_scores']}
    # Cache keys for Joint include the entire packet. No ranking, prior or head is imported.
    return existing(old, dict(chunks=[chunks[d['chunk_id']] for d in old['documents']], u=u))


def run(shard, shards, output):
    audit, model_hash, previous = inventory()
    manifest, rows, summary = frozen('test')
    verify_only = output is not None
    if verify_only:
        index = checked(base.BUNDLE/'manifest.json', base.verify(full=False)['manifest_sha256'])
        identities = {arm: checked(base.BUNDLE/f'test/{arm}/summary.json', index[f'test/{arm}/summary.json'])['identity']
                      for arm in ('E0', 'E4')}
        model = None
    else:
        require(0 <= shard < shards, 'Invalid GPU shard')
        model = load(previous)
        rows = rows[shard::shards]
    counts, values, cases = Counter(), defaultdict(list), {}
    start = time.monotonic()
    for i, row in enumerate(rows, 1):
        key = f"{row['position']:04d}.json"
        inp, ref = read_case(manifest, summary, row)
        reuse = imported(row, inp, key, audit, model_hash)
        identity = dict(source=audit['checkpoint_sha256'][f'arms/8B/cases/{key}'], model=model_hash,
                        input=row['input_sha256'], script=sha(Path(__file__)), engine=sha(Path(__file__).with_name('score_e5_views.py')))
        path = OUT / 'capacity' / key
        saved = sealed(path) if path.exists() else None
        require((saved is not None and saved['identity'] == identity) or (not verify_only and saved is None),
                'Missing or changed checkpoint')
        result = compute(model, inp['query'], {d['chunk_id']: d for d in inp['documents']},
                         {'8B': make_view(inp)}, reuse, saved)
        if not saved:
            seal(path, dict(identity=identity, **result))
        cases[key] = sha(path)
        if verify_only:
            runs = {'8B': result['ranks']['8B'], 'E5': ref}
            for arm, label in (('E0', '0.6B'), ('E4', '4B')):
                name = f'test/{arm}/cases/{key}'
                require(sha(base.BUNDLE / name) == index[name] and index[f'inputs/{key}'] == row['input_sha256'],
                        'Mismatched capacity inputs')
                rec = sealed(base.BUNDLE / name)
                replay(inp, rec, dict(**identities[arm], input=row['input_sha256'], reused_case=None))
                runs[label] = rec
            for n in ('0.6B', '4B', '8B', 'E5'):
                for field, suffix in (('order', '_Max'), ('ranking', '')):
                    values[n+suffix].append(metrics(row, runs[n][field]))
            for stage, total in [('max', len(inp['documents'])), ('joint', min(10, len(inp['paths'])))]:
                counts[stage + '_total'] += total
                counts[stage + '_fresh'] += result['cost'][stage]['rows']
        if i == 1 or i % 25 == 0 or i == len(rows):
            print('8B', shard, i, '/', len(rows), round(time.monotonic()-start, 2), flush=True)
    if verify_only:
        flags = [r['status'] == 'failed' for r in rows]
        pairs = [('4B', '0.6B'), ('8B', '4B'), ('8B', '0.6B'), ('E5', '0.6B'), ('E5', '4B'), ('E5', '8B')]
        publish(output, 'capacity', rows, {n: np.array(v) for n, v in values.items()}, dict.fromkeys(values, flags),
                pairs, dict(scores=counts, cases=cases, model_sha256=model_hash))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--shard', type=int)
    mode.add_argument('--analyze', type=Path)
    p.add_argument('--shards', type=int, default=2)
    args = p.parse_args()
    run(args.shard, args.shards, args.analyze)
