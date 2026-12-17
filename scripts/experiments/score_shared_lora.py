"""Audited Max scores for the training split and shared production scorers."""
import argparse
from collections import Counter
from pathlib import Path
import time

from prepare_shared_lora import CFG, CONFIG, ROOT, OUT, checked, read, save, sha, require, digest
from bug_localization.shared_lora import file_max, select_pairs
from bug_localization.sharded_reranking import ShardedLocalReranker
from rghr_rerank import seal, sealed

BASE_CONFIG = ROOT / 'configs/retrieval/reranker.json'


def load_scorer(role, device):
    import torch
    torch.set_num_threads(4)
    torch.cuda.set_device(device)
    c = read(BASE_CONFIG)
    c.update(model_path=CFG['teacher' if role == 'teacher' else 'student'], device=device,
             batch_size=CFG['student_batch'][0], max_tokens=CFG['chunk_max_tokens'])
    return ShardedLocalReranker(ROOT, c)


def score(rr, query, texts, role, joint=False):
    """Use a stable length ordering within a report, scatter back to the original order."""
    import torch
    rr.config['batch_size'] = CFG['teacher_batch' if role == 'teacher' else 'student_batch'][int(joint)]
    rr.config['max_tokens'] = CFG['joint_max_tokens' if joint else 'chunk_max_tokens']
    indices = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    torch.cuda.synchronize()
    start = time.perf_counter()
    values = rr.score(query, [texts[i] for i in indices])
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    scores = [None] * len(indices)
    for i, row in zip(indices, values, strict=True):
        scores[i] = row['score']
    return scores, dict(seconds=elapsed, tokens=sum(v['input_tokens'] for v in values),
                        rows=len(indices), peak_mib=torch.cuda.max_memory_allocated() / 2**20)


def train_inputs(role):
    train = read(OUT / 'data/train.json')
    if role == 'teacher':
        samples = read(OUT / 'data/pairs.json')
        return [(r, samples[r['id']]) for r in train if r['id'] in samples]
    return [(r, None) for r in train]


def case_path(role, row):
    return OUT / 'supervision' / role / f"{row['position']:04d}.json"


def selected(inp, pairs):
    if pairs is None:
        return inp['paths'], inp['documents']
    keys = {p[k] for p in pairs for k in ('left', 'right')}
    return ([p for p in inp['paths'] if p in keys],
            [d for d in inp['documents'] if d['file_path'] in keys])


def scoring_protocol(role):
    return dict(role=role, config=sha(CONFIG), scorer=sha(Path(__file__)),
                reranker=sha(BASE_CONFIG), inventory=sha(OUT / 'data/train.json'),
                pairs=sha(OUT / 'data/pairs.json') if role == 'teacher' else None,
                files={f: sha(ROOT / 'src/bug_localization' / f)
                       for f in ('reranking.py', 'sharded_reranking.py', 'shared_lora.py')})


def run(role, device, shard, shards):
    require(0 <= shard < shards, 'Invalid shard')
    rr = load_scorer(role, device)
    protocol = scoring_protocol(role)
    identity = {k: v for k, v in rr.identity.items() if k != 'device'}
    path = OUT / 'supervision' / role / 'model.json'
    save(path, dict(protocol=protocol, model=identity))
    rows = train_inputs(role)[shard::shards]
    start = time.monotonic()
    for i, (row, pairs) in enumerate(rows, 1):
        dest = case_path(role, row)
        if dest.is_file():
            rec = sealed(dest)
            require(rec['input_sha256'] == row['input_sha256'] and rec['model'] == sha(path),
                    'Wrong training cache')
        else:
            inp = checked(ROOT / row['input_file'], row['input_sha256'])
            paths, docs = selected(inp, pairs)
            scores, cost = score(rr, inp['query'], [d['embedding_text'] for d in docs], role)
            order, z = file_max(paths, docs, scores)
            seal(dest, dict(input_sha256=row['input_sha256'], model=sha(path), scores=scores,
                            order=order, z=z, cost=cost, id=row['id']))
        if i % 10 == 0 or i == len(rows):
            print(role, shard, i, '/', len(rows), round(time.monotonic()-start, 2), flush=True)


def finalize(role):
    model = OUT / 'supervision' / role / 'model.json'
    require(read(model)['protocol'] == scoring_protocol(role), 'Scorer or split changed')
    result, excluded, stats, files = {}, [], Counter(), {}
    for row, pairs in train_inputs(role):
        case = case_path(role, row)
        rec = sealed(case)
        require(rec['model'] == sha(model) and rec['input_sha256'] == row['input_sha256']
                and rec['id'] == row['id'], 'Training identity mismatch')
        files[case.name] = sha(case)
        inp = checked(ROOT / row['input_file'], row['input_sha256'])
        paths, docs = selected(inp, pairs)
        order, z = file_max(paths, docs, rec['scores'])
        require(order == rec['order'] and z == rec['z'], 'Score replay failed')
        if role == 'base':
            pairs = select_pairs(row['id'], order, row['gold'], CFG['pair_seed'])
            if not pairs:
                excluded.append(dict(id=row['id'], position=row['position'], reason='no_recalled_positive'))
                continue
            result[row['id']] = pairs
        else:
            result[row['id']] = z
            for pair in pairs:
                margin = z[pair['left']] - z[pair['right']]
                stats['positive' if margin > 0 else 'negative' if margin < 0 else 'zero'] += 1
        require(len(pairs) == CFG['pairs_per_report'] and
                all(p['left'] in row['gold'] and p['right'] not in row['gold'] for p in pairs),
                'Inconsistent gold pairs')
        stats.update(p['kind'] for p in pairs)
    require(len(result) == CFG['train_reports'], 'Wrong training count')
    name = 'pairs' if role == 'base' else 'teacher_scores'
    save(OUT / 'data' / (name + '.json'), result)
    summary = dict(reports=len(result), excluded=excluded, statistics=dict(stats), model=sha(model),
                   output=sha(OUT / 'data' / (name + '.json')), cases=files)
    save(model.parent / 'audit.json', summary)
    print(role, len(result), 'excluded', len(excluded), stats)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('role', choices=('base', 'teacher'))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--finalize', action='store_true')
    args = p.parse_args()
    if args.finalize:
        finalize(args.role)
    else:
        run(args.role, args.device, args.shard, args.shards)
