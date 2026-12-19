"""Incremental E5 scoring on a report's views. Reuse only identical inputs to the same head."""
import argparse
from pathlib import Path
import sys
import time

from prepare_e5_views import OUT, ROUTES, BLOCKS
from prepare_shared_lora import ROOT, require, sha
from rghr_rerank import digest, seal, sealed
from run_current_abc import load_model
from score_shared_lora import score
from bug_localization.evidence_packets import file_packets
from bug_localization.shared_lora import file_max, fuse
from bug_localization.swe_protocol import SWEProtocol

sys.path.insert(0, str(ROOT / 'scripts/analysis'))
from e5_supplement import frozen, read_case


def make_view(inp):
    chunks = {p: [] for p in inp['paths']}
    for d in inp['documents']:
        chunks[d['file_path']].append(d['chunk_id'])
    return dict(chunks=chunks, prior=inp['prior'])


def existing(inp, rec):
    chunks = {d['chunk_id']: v for d, v in zip(inp['documents'], rec['chunks'], strict=True)}
    joint = {digest(p['document']): rec['u'][p['file_path']] for p in file_packets(inp['documents'])
             if p['file_path'] in rec['u']}
    require(len(chunks) == len(rec['chunks']) and len(joint) == len(rec['u']), 'Repeated input')
    return {'max': chunks, 'joint': joint}


def stage_scores(model, query, texts, stage, reuse, saved):
    missing = {k: t for k, t in texts.items() if k not in reuse}
    if saved is not None:
        fresh, cost = saved['scores'][stage], saved['cost'][stage]
        require(missing.keys() == fresh.keys() and cost['rows'] == len(fresh), 'Wrong supplemental scores')
    elif missing:
        require(model is not None, 'Unscored documents')
        values, cost = score(model, query, list(missing.values()), 'kd', joint=stage == 'joint')
        fresh = dict(zip(missing, values, strict=True))
    else:
        fresh, cost = {}, dict(rows=0, seconds=0., tokens=0)
    reuse.update(fresh)
    return fresh, cost


def rerank(order, z, u, prior, depth):
    head = order[:depth]
    require(set(head) <= u.keys(), 'Missing joint score')
    return sorted(head, key=lambda p: -(.75*z[p] + .25*u[p] + 4*prior[p])) + order[depth:]


def compute(model, query, documents, views, reuse, saved=None, depth=10):
    """No evaluation labels. All shared evidence is scored once within the same report."""
    scores, costs, batches, ranks = {}, {}, {}, {}
    for name, view in views.items():
        chunks = view['chunks']
        require(chunks.keys() == view['prior'].keys() and len(chunks) <= 50 and
                all(1 <= len(ids) <= 3 and all(documents[c]['file_path'] == p for c in ids)
                    for p, ids in chunks.items()), 'Mismatched evidence')
        batches[name] = [documents[c] for ids in chunks.values() for c in ids]
    texts = {d['chunk_id']: d['embedding_text'] for batch in batches.values() for d in batch}
    scores['max'], costs['max'] = stage_scores(model, query, texts, 'max', reuse['max'], saved)
    packets, packet_ids = {}, {}
    for name, batch in batches.items():
        paths = list(views[name]['chunks'])
        order, z = file_max(paths, batch, [reuse['max'][d['chunk_id']] for d in batch])
        ranks[name] = dict(order=order, z=z)
        docs = {p['file_path']: p['document'] for p in file_packets(batch)}
        packet_ids[name] = {p: digest(docs[p]) for p in order[:depth]}
        packets.update({key: docs[p] for p, key in packet_ids[name].items()})
    scores['joint'], costs['joint'] = stage_scores(model, query, packets, 'joint', reuse['joint'], saved)
    for name, r in ranks.items():
        u = {p: reuse['joint'][key] for p, key in packet_ids[name].items()}
        order, z, prior = r['order'], r['z'], views[name]['prior']
        if depth == 10:
            r.update(ranking=fuse(order, z, u, prior))
        else:
            for k in (10, 20, 50):
                r[f'K{k}'] = rerank(order, z, u, prior, k)
    if saved is not None:
        require(ranks == saved['ranks'], 'Saved rankings do not replay')
    return dict(scores=scores, cost=costs, ranks=ranks)


def process(stage, row, manifest, summary, model=None):
    key = f"{row['position']:04d}.json"
    inp, ref = read_case(manifest, summary, row)
    reuse = existing(inp, ref)
    identity = dict(stage=stage, case=summary['checksums'][str(row['position'])],
                    scorer=sha(Path(__file__)), input=row['input_sha256'])
    query = inp['query']
    if stage == 'depth':
        docs = {d['chunk_id']: d for d in inp['documents']}
        views = {'C3': make_view(inp)}
    else:
        path = OUT / 'views' / key
        data = sealed(path)
        require(data['identity']['frozen'] == row['input_sha256'] and
                all(row[k] == v for k, v in data['meta'].items()), 'Changed route input')
        if inp['status'] == 'ok':
            require(data['query'] == query, 'C query differs')
        identity['views'] = sha(path)
        query, docs = data['query'], data['documents']
        views = {k: data['views'].get(k, dict(chunks={}, prior={}))
                 for k in (ROUTES if stage == 'routes' else BLOCKS)}
        if stage == 'blocks':
            prior = OUT / 'routes' / key
            record = sealed(prior)
            require(record['identity'] == dict(identity, stage='routes'), 'Changed route scores')
            identity['routes'] = sha(prior)
            for role in reuse:
                reuse[role].update(record['scores'][role])
    path = OUT / stage / key
    saved = sealed(path) if path.is_file() else None
    if saved:
        require(saved['identity'] == identity, 'Changed scoring lineage')
    result = compute(model, query, docs, views, reuse, saved, 50 if stage == 'depth' else 10)
    if stage == 'depth':
        require(result['ranks']['C3']['K10'] == ref['ranking'], 'Different K10')
    if not saved:
        require(model is not None, 'Missing GPU output')
        seal(path, dict(identity=identity, **result))
    return result, views, ref


def run(stage, shard, shards, limit):
    require(0 <= shard < shards, 'Invalid shard')
    manifest, rows, summary = frozen('test')
    model = load_model('cuda:0')
    start = time.monotonic()
    selected = rows[shard::shards][:limit]
    for i, row in enumerate(selected, 1):
        process(stage, row, manifest, summary, model)
        if i % 20 == 0 or i in (1, len(selected)):
            print(stage, shard, i, '/', len(selected), 'seconds', round(time.monotonic()-start, 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('routes', 'blocks', 'depth'))
    parser.add_argument('--shard', type=int, required=True)
    parser.add_argument('--shards', type=int, default=2)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    run(args.stage, args.shard, args.shards, args.limit)
