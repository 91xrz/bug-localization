"""Frozen SWE500 full-C capacity comparison; fresh pretrained scores in each arm."""
import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.batch import write_json
from bug_localization.bm25 import ranking_metrics
from bug_localization.evidence_packets import file_packets
from bug_localization.sharded_reranking import ShardedLocalReranker, weight_files
from bug_localization.snapshot import sha256_file

CONFIG = ROOT / 'configs/experiments/reranker_capacity500_20261202.json'
IDENTITY = ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha',
            'query_sha256', 'labels_sha256')
METRICS = {'MAP@10': 'average_precision_at_k', 'MRR@10': 'reciprocal_rank_at_k',
           'Top1': 'top_1', 'Top5': 'top_5', 'Top10': 'top_10', 'Recall@10': 'recall_at_k',
           'Hit50': 'hit50', 'Recall50': 'recall50'}


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, value)


def checked(path, expected):
    if sha256_file(path) != expected:
        raise ValueError('Checksum mismatch: ' + str(path))
    return read(path)


def metrics(order, gold):
    at50 = ranking_metrics(order, gold, 50)
    return {**ranking_metrics(order, gold, 10), 'hit50': int(at50['retrieved_gold_files'] > 0),
            'recall50': at50['recall_at_k']}


def max_order(order, chunk_scores):
    if len(order) != len(set(order)):
        raise ValueError('Duplicate candidates')
    grouped = defaultdict(list)
    ids = set()
    for row in chunk_scores:
        if row['chunk_id'] in ids or not math.isfinite(row['score']):
            raise ValueError('Duplicate or nonfinite chunk scores')
        ids.add(row['chunk_id'])
        grouped[row['file_path']].append(row['score'])
    if set(grouped) != set(order):
        raise ValueError('Incomplete chunk coverage')
    z = {p: max(grouped[p]) for p in order}
    ranks = {p: i for i, p in enumerate(order)}
    return sorted(order, key=lambda p: (-z[p], ranks[p])), z


def rank_scores(order, chunk_scores, joint_scores, prior, packet_weight=.25, prior_weight=4., head=10):
    """Max ties follow AB; refinement ties follow this model's own Max ranking."""
    if set(prior) != set(order):
        raise ValueError('Invalid candidate/prior inventory')
    base, z = max_order(order, chunk_scores)
    joint = {row['file_path']: row['score'] for row in joint_scores}
    # Historical reproduction provides all50; current inference needs only head10.
    if len(joint) != len(joint_scores) or set(joint) not in (set(base[:head]), set(order)):
        raise ValueError('Incomplete joint score coverage')
    if not all(math.isfinite(x) for x in [*joint.values(), *prior.values()]):
        raise ValueError('Nonfinite scores or prior')
    values = {p: (1-packet_weight)*z[p] + packet_weight*joint[p] + prior_weight*prior[p] for p in base[:head]}
    ties = {p: i for i, p in enumerate(base)}
    combined = sorted(base[:head], key=lambda p: (-values[p], ties[p])) + base[head:]
    return {'AB': list(order), 'Max': base, 'ABC': combined}


def model_hashes(path):
    names = weight_files(path) + ['config.json', 'tokenizer.json', 'tokenizer_config.json']
    names += [n for n in ('special_tokens_map.json', 'chat_template.jinja') if (path / n).exists()]
    return {n: sha256_file(path / n) for n in names}


def prepare(out):
    cfg = read(CONFIG)
    src, ref = ROOT / cfg['prepared_run'], ROOT / cfg['reference_run']
    selection = read(ROOT / cfg['selection'])
    samples = selection['samples']
    if len(samples) != 500 or [r['position'] for r in samples] != list(range(1, 501)):
        raise ValueError('Expected original fixed500 order')
    original = {r['position']: r for r in read(src / 'prepared_index.json')}
    reference = {r['position']: r for r in read(ref / 'plan.json')}
    if read(ref / 'verification.json')['status'] != 'passed':
        raise ValueError('Historical comparison is not verified')
    source_config = read(src / 'protocol.json')['reranker']
    if source_config != read(ROOT / cfg['reranker_config']):
        raise ValueError('Historical chunk scorer settings changed')
    joint_config = read(ref / 'protocol.json')['reranker']
    if {k: v for k, v in joint_config.items() if k not in ('batch_size', 'max_tokens')} != {
            k: v for k, v in source_config.items() if k not in ('batch_size', 'max_tokens')}:
        raise ValueError('Historical joint scorer differs beyond batch/input limits')
    if source_config['max_tokens'] != cfg['chunk_max_tokens'] or joint_config['max_tokens'] != cfg['joint_max_tokens']:
        raise ValueError('Input budgets changed')
    out.mkdir(parents=True, exist_ok=False)
    source_paths = [CONFIG, ROOT / cfg['selection'], ROOT / cfg['reranker_config'],
                    src / 'prepared_index.json', src / 'protocol.json', ref / 'plan.json',
                    ref / 'protocol.json', ref / 'summary.json', ref / 'verification.json']
    code_paths = [Path(__file__), *[ROOT / 'src/bug_localization' / (n + '.py') for n in
                  ('reranking', 'sharded_reranking', 'evidence_packets', 'bm25', 'batch', 'snapshot')]]
    plan, historical, sources = [], [], {}
    for sample in samples:
        pos = sample['position']
        entry, rp = original[pos], reference[pos]
        sp, fp = src / entry['path'], ref / rp['feature_file']
        source = checked(sp, entry['sha256'])
        feature = checked(fp, rp['feature_sha256'])
        casepath = ref / 'cases' / f'{pos:03d}.json'
        old_case = read(casepath)
        if any(sample[k] != r[k] for r in (source, feature, rp) for k in IDENTITY):
            raise ValueError('Source identity mismatch')
        if source['status'] != feature['status'] or feature['status'] != old_case['status']:
            raise ValueError('Failure status changed')
        meta = {k: sample[k] for k in IDENTITY}
        if source['status'] == 'ok':
            order = source['new_order']
            if order != feature['new_AB'] or len(order) != 50 or len(set(order)) != 50:
                raise ValueError('Frozen AB50 mismatch')
            docs = [d for d in source['documents'] if d['file_path'] in set(order)]
            expected_ids = {cid for p in order for cid in source['chunk_ids'][p]}
            if {d['chunk_id'] for d in docs} != expected_ids or len(docs) != len(expected_ids):
                raise ValueError('Selected chunk inventory changed')
            packets = file_packets(docs)
            for packet in packets:
                digest = hashlib.sha256(json.dumps({'query': source['query'], 'packet': packet}, sort_keys=True).encode()).hexdigest()
                if digest != feature['packet_inputs_sha256'][packet['file_path']]:
                    raise ValueError('Historical query/file packet text changed')
            rec = read(ref / 'records' / f'{pos:03d}.json')
            addedpath = ref / rec['path']
            added = checked(addedpath, rec['sha256'])
            joint = {**feature['cached_joint'], **{r['file_path']: r for r in added['scores']}}
            chunks = [{'chunk_id': f'{p}:{i}', 'file_path': p, 'score': score}
                      for p in order for i, score in enumerate(feature['chunks'][p])]
            old_orders = rank_scores(order, chunks, [joint[p] for p in order], {p: feature['prior'][p] for p in order})
            if any(old_orders[k] != old_case['orders'][v] for k, v in
                   [('AB', 'new_AB'), ('Max', 'new_pool_Max'), ('ABC', 'new_pool_new_C')]):
                raise ValueError('Historical rankings do not reproduce')
            if source['ground_truth'] != feature['gold'] or feature['gold'] != old_case['gold']:
                raise ValueError('Labels changed')
            inp = {**meta, 'status': 'ok', 'query': source['query'], 'new_order': order,
                   'documents': docs, 'packets': packets}
            prior = {p: feature['prior'][p] for p in order}
            sources[str(addedpath.resolve())] = rec['sha256']
        else:
            inp = {**meta, 'status': 'failed', 'query': '', 'new_order': [], 'documents': [], 'packets': []}
            old_orders = {k: [] for k in ('AB', 'Max', 'ABC')}
            prior = {}
        historical_metrics = {k: metrics(v, feature['gold']) for k, v in old_orders.items()}
        for name, oldname in [('AB', 'new_AB'), ('Max', 'new_pool_Max'), ('ABC', 'new_pool_new_C')]:
            if historical_metrics[name] != old_case['metrics'][oldname]:
                raise ValueError('Historical metrics do not reproduce')
        feat = {**meta, 'status': inp['status'], 'gold': feature['gold'], 'prior': prior,
                'historical_orders': old_orders, 'historical_metrics': historical_metrics,
                'error': feature.get('error')}
        ip, op = out / 'inputs' / f'{pos:03d}.json', out / 'features' / f'{pos:03d}.json'
        save(ip, inp); save(op, feat)
        plan.append({**meta, 'status': inp['status'], 'input_file': str(ip.relative_to(out)),
                     'input_sha256': sha256_file(ip), 'feature_file': str(op.relative_to(out)),
                     'feature_sha256': sha256_file(op)})
        historical.append(historical_metrics)
        sources.update({str(sp.resolve()): entry['sha256'], str(fp.resolve()): rp['feature_sha256'],
                        str(casepath.resolve()): sha256_file(casepath)})
        if pos % 100 == 0:
            print(f'prepared {pos}/500', flush=True)
    if [r['position'] for r in plan if r['status'] != 'ok'] != [308]:
        raise ValueError('Historical fixed failure set changed')
    summaries = {method: {'reports': 500, **{label: sum(row[method][key] for row in historical)/500
                                           for label, key in METRICS.items()}} for method in ('AB', 'Max', 'ABC')}
    reference_summary = read(ref / 'summary.json')
    for name, oldname in [('AB', 'new_AB'), ('Max', 'new_pool_Max'), ('ABC', 'new_pool_new_C')]:
        if any(abs(value-reference_summary[oldname][key]) > 1e-12 for key, value in summaries[name].items()):
            raise ValueError('Historical500 aggregate does not reproduce')
    save(out / 'selection.json', selection)
    save(out / 'plan.json', plan)
    save(out / 'historical_summary.json', summaries)
    fingerprints, download_metadata = {}, {}
    for arm, spec in cfg['arms'].items():
        print('hash model', arm, flush=True)
        model_dir = ROOT / spec['model_path']
        fingerprints[arm] = model_hashes(model_dir)
        download_metadata[arm] = {}
        for name, digest in fingerprints[arm].items():
            metadata = model_dir / '.cache/huggingface/download' / (name + '.metadata')
            if not metadata.exists():
                if arm == '8B' and name.endswith('.safetensors'):
                    raise ValueError('Missing8B download checksum metadata: ' + name)
                continue
            lines = metadata.read_text().splitlines()
            if len(lines) < 2:
                raise ValueError('Malformed download metadata')
            revision, etag = lines[:2]
            if len(etag) == 64 and etag != digest:
                raise ValueError('Downloaded model checksum disagrees with Hugging Face ETag: ' + name)
            if arm == '8B' and revision != '77d193c791ed757ca307ee72715aa132723da912':
                raise ValueError('Unexpected8B download revision')
            download_metadata[arm][name] = {'revision': revision, 'etag': etag, 'sha256_etag_verified': len(etag) == 64}
    protocol = {'config': cfg, 'reranker': source_config, 'created_unix': time.time(),
                'model_files_sha256': fingerprints, 'download_metadata': download_metadata,
                'files_sha256': {**sources, **{str(p.resolve()): sha256_file(p) for p in source_paths + code_paths}},
                'plan_sha256': sha256_file(out / 'plan.json'), 'selection_sha256': sha256_file(out / 'selection.json'),
                'historical_summary_sha256': sha256_file(out / 'historical_summary.json')}
    save(out / 'protocol.json', protocol)
    save(out / 'preparation.json', {'reports': len(plan), 'failed_positions': [r['position'] for r in plan if r['status'] != 'ok'],
                                   'historical_reproduction': 'passed', 'total_chunks': sum(len(read(out/r['input_file'])['documents']) for r in plan),
                                   'total_packets': sum(len(read(out/r['input_file'])['packets']) for r in plan)})
    save(out / 'status.json', {'stage': 'prepared', 'created_unix': time.time()})
    print(json.dumps(summaries, indent=2), flush=True)


def verify(out):
    protocol = read(out / 'protocol.json')
    for name, checksum in protocol['files_sha256'].items():
        if sha256_file(Path(name)) != checksum:
            raise ValueError('Frozen dependency changed: ' + name)
    checked(out / 'selection.json', protocol['selection_sha256'])
    checked(out / 'historical_summary.json', protocol['historical_summary_sha256'])
    checked(out / 'plan.json', protocol['plan_sha256'])
    return protocol


def worker(out, arm, device, limit=None):
    import torch
    torch.set_num_threads(4)
    protocol = verify(out)
    cfg = protocol['config']
    spec = cfg['arms'][arm]
    folder = out / 'arms' / arm
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plans = read(out / 'plan.json')
        if limit is not None:
            if limit < 1:
                raise ValueError('limit must be positive')
            plans = plans[:limit]
        config = {**protocol['reranker'], 'model_path': spec['model_path'], 'device': device,
                  'batch_size': spec['chunk_batch_size'], 'max_tokens': cfg['chunk_max_tokens']}
        loading_start = time.perf_counter()
        scorer = ShardedLocalReranker(ROOT, config)
        loading_seconds = time.perf_counter() - loading_start
        if scorer.identity['files_sha256'] != protocol['model_files_sha256'][arm]:
            raise ValueError('Frozen model checkpoint changed')
        model_path = folder / 'model.json'
        if model_path.exists():
            if read(model_path) != scorer.identity:
                raise ValueError('Resume model/runtime identity changed')
        else:
            save(model_path, scorer.identity)
        model_sha, protocol_sha = sha256_file(model_path), sha256_file(out / 'protocol.json')
        save(folder / 'worker.json', {'pid': os.getpid(), 'arm': arm, 'device': device,
                                     'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                                     'loading_seconds': loading_seconds, 'started_unix': time.time()})
        processed, reused = 0, 0
        for plan in plans:
            pos = plan['position']
            inp = checked(out / plan['input_file'], plan['input_sha256'])
            target, record = folder / 'cases' / f'{pos:03d}.json', folder / 'records' / f'{pos:03d}.json'
            provenance = {'input_sha256': plan['input_sha256'], 'feature_sha256': plan['feature_sha256'],
                          'protocol_sha256': protocol_sha, 'model_identity_sha256': model_sha, 'arm': arm}
            if record.exists():
                rec = read(record)
                if folder / rec['path'] != target:
                    raise ValueError('Resume record path changed')
                previous = checked(target, rec['sha256'])
                if any(previous.get(k) != v for k, v in provenance.items()):
                    raise ValueError('Resume checkpoint provenance changed')
                reused += 1
            else:
                chunks, joint = [], []
                timing = {'chunk_seconds': 0., 'joint_seconds': 0., 'scoring_seconds': 0.}
                peaks = {'peak_allocated_mib': 0., 'peak_reserved_mib': 0.}
                if inp['status'] == 'ok':
                    torch.cuda.synchronize(scorer.model.device)
                    torch.cuda.reset_peak_memory_stats(scorer.model.device)
                    for phase, docs, batch, budget in [
                        ('chunk', inp['documents'], spec['chunk_batch_size'], cfg['chunk_max_tokens']),
                        ('joint', inp['packets'], spec['joint_batch_size'], cfg['joint_max_tokens'])]:
                        if phase == 'joint':
                            base, _ = max_order(inp['new_order'], chunks)
                            head = set(base[:cfg['head']])
                            docs = [p for p in docs if p['file_path'] in head]
                        scorer.config.update(batch_size=batch, max_tokens=budget)
                        torch.cuda.synchronize(scorer.model.device)
                        started = time.perf_counter()
                        text_key = 'embedding_text' if phase == 'chunk' else 'document'
                        values = scorer.score(inp['query'], [d[text_key] for d in docs])
                        torch.cuda.synchronize(scorer.model.device)
                        timing[phase + '_seconds'] = time.perf_counter() - started
                        if len(values) != len(docs):
                            raise ValueError('Incomplete model scores')
                        if phase == 'chunk':
                            chunks = [{k: d[k] for k in ('chunk_id', 'file_path')} | v for d, v in zip(docs, values)]
                        else:
                            joint = [{'file_path': d['file_path'], **v} for d, v in zip(docs, values)]
                    timing['scoring_seconds'] = timing['chunk_seconds'] + timing['joint_seconds']
                    peaks = {'peak_allocated_mib': torch.cuda.max_memory_allocated(scorer.model.device)/2**20,
                             'peak_reserved_mib': torch.cuda.max_memory_reserved(scorer.model.device)/2**20}
                feat = checked(out / plan['feature_file'], plan['feature_sha256'])
                orders = (rank_scores(inp['new_order'], chunks, joint, feat['prior'], cfg['packet_weight'], cfg['prior_weight'], cfg['head'])
                          if inp['status'] == 'ok' else {k: [] for k in ('AB', 'Max', 'ABC')})
                result = {**{k: plan[k] for k in IDENTITY}, **provenance, 'status': inp['status'],
                          'chunk_scores': chunks, 'joint_scores': joint, 'orders': orders,
                          'metrics': {k: metrics(v, feat['gold']) for k, v in orders.items()},
                          'timing': timing, **peaks}
                save(target, result)
                save(record, {'path': str(target.relative_to(folder)), 'sha256': sha256_file(target)})
            processed += 1
            save(folder / 'progress.json', {'arm': arm, 'processed': processed, 'selected': len(plans),
                                           'total': 500, 'position': pos, 'reused': reused,
                                           'stage': 'running', 'updated_unix': time.time()})
            print(f'{arm} {processed}/{len(plans)} position={pos} reused={reused}', flush=True)
        save(folder / 'progress.json', {'arm': arm, 'processed': processed, 'selected': len(plans),
                                       'total': 500, 'reused': reused,
                                       'stage': 'completed' if len(plans) == 500 else 'partial', 'updated_unix': time.time()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'worker', 'verify'])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--arm', choices=['0.6B', '4B', '8B'])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    out = (ROOT / (args.output or read(CONFIG)['output'])).resolve()
    if args.command == 'prepare':
        prepare(out)
    elif args.command == 'verify':
        verify(out)
        print('verified', flush=True)
    else:
        if args.arm is None:
            parser.error('worker requires --arm')
        try:
            worker(out, args.arm, args.device, args.limit)
        except Exception:
            save(out / 'arms' / args.arm / 'error.json', {'error': traceback.format_exc(), 'time': time.time()})
            raise


if __name__ == '__main__':
    main()
