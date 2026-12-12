"""Extend the frozen4B/8B full-C experiment to SWE2294 with verified500 reuse."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments'), str(ROOT / 'scripts/retrieval')]
from run_current_baseline import load_current, rank_fixed
from run_ab_structure_c500 import field, mixed_ids, extract_chunks
from run_reranker_capacity500 import read, save, checked, metrics, max_order, rank_scores, IDENTITY, METRICS
from bug_localization.evidence_packets import file_packets
from bug_localization.lightweight_hypothesis import normalize
from bug_localization.sharded_reranking import ShardedLocalReranker
from bug_localization.snapshot import sha256_file

CONFIG = ROOT / 'configs/experiments/reranker_capacity_full_20261202.json'
CROSS_IDENTITY = tuple(k for k in IDENTITY if k != 'position')


def same_identity(left, right, keys=CROSS_IDENTITY):
    if any(left[k] != right[k] for k in keys):
        raise ValueError('Report identity mismatch')


def agree_cache_inputs(inp, feat, cached_input, cached_feature):
    same_identity(inp, cached_input)
    same_identity(feat, cached_feature)
    for key in ('status', 'query', 'new_order', 'documents', 'packets'):
        if inp[key] != cached_input[key]:
            raise ValueError('Cached500 input differs: ' + key)
    for key in ('status', 'gold', 'prior'):
        if feat[key] != cached_feature[key]:
            raise ValueError('Cached500 feature differs: ' + key)


def source_case(sample, cfg, indexes, baseline, prefix, source_checkpoints):
    """Reconstruct the exact original500 evidence policy at any full-corpus row."""
    src = {key: rows[sample['dataset_row']] for key, rows in indexes.items()}
    for value in src.values():
        same_identity(sample, value, IDENTITY)
    recall, oldroot, abroot, study = [ROOT / cfg[k] for k in ('recall_run', 'old_c_run', 'baseline_run', 'ab_study')]
    ledger = {}
    def load_source(path, checksum):
        value = checked(path, checksum)
        ledger[str(path.resolve())] = checksum
        return value
    newpath = abroot / src['new']['result_file']
    new = load_source(newpath, src['new']['result_sha256'])
    same_identity(sample, new, IDENTITY)
    if src['b']['status'] != 'ok':
        if any(src[k]['status'] != 'failed' for k in ('new', 'old')):
            raise ValueError('Upstream failure disagreement')
        return {'status': 'failed', 'query': '', 'new_order': [], 'documents': [], 'packets': []}, {
            'gold': new['ground_truth'], 'prior': {}, 'ab_metrics': metrics([], new['ground_truth']),
            'error': src['b'].get('error', new.get('error'))}, ledger
    if any(src[k]['status'] != 'ok' for k in src):
        raise ValueError('Unexpected dependency status')
    oldpath = oldroot / src['old']['result_file']
    old = load_source(oldpath, src['old']['result_sha256'])
    same_identity(sample, old, IDENTITY)
    if old['ground_truth'] != new['ground_truth']:
        raise ValueError('Old/new gold disagreement')
    priorpath = study / 'inputs' / f"{sample['position']:04d}.json"
    ab = load_source(priorpath, source_checkpoints[str(sample['position'])]['prepared_inputs'])
    same_identity(sample, ab['sample'], IDENTITY)
    neworder = [row['file_path'] for row in new['ranking']]
    if neworder != rank_fixed(ab, baseline) or not 1 <= len(neworder) <= 50:
        raise ValueError('Frozen AB candidate pool differs')
    a, b = {}, {}
    for key, dest in [('a', a), ('b', b)]:
        path = recall / src[key]['result_file']
        if sha256_file(path) != src[key]['result_sha256']:
            raise ValueError('Retrieval checksum mismatch: ' + str(path))
        ledger[str(path.resolve())] = src[key]['result_sha256']
        dest['ranking'] = field(path, 'ranking')
        if key == 'a':
            query = field(path, 'query_info')['embedding_text']
            if not query.startswith(prefix) or query[len(prefix):] != old['query']:
                raise ValueError('Original C query differs')
    oldorder = old['ab_ranking']
    union = list(dict.fromkeys(oldorder + neworder))
    ids = mixed_ids(union, a['ranking'], b['ranking'])
    oldids = [cid for path in oldorder for cid in ids[path]]
    if oldids != [row['chunk_id'] for row in old['scored_chunks']]:
        raise ValueError('Original selected evidence policy differs')
    lookup = {row['chunk_id']: row for row in old['scored_chunks']}
    wanted = {cid for path in neworder for cid in ids[path]} - lookup.keys()
    if wanted:
        chunkpath = recall / src['a']['assets'] / 'chunks.json'
        # Every extracted chunk verifies its content-addressed chunk ID internally.
        lookup.update(extract_chunks(chunkpath, wanted))
        ledger[str(chunkpath.resolve())] = old['source_hashes'].get(str(chunkpath.resolve()),
                                                                 old['source_hashes'].get(str(chunkpath)))
        if ledger[str(chunkpath.resolve())] is None:
            raise ValueError('Missing source chunk inventory fingerprint')
    ordered = list(dict.fromkeys(oldids + [cid for path in neworder for cid in ids[path]]))
    pool = set(neworder)
    docs = [{key: lookup[cid][key] for key in ('chunk_id', 'file_path', 'embedding_text', 'start_line', 'end_line')}
            for cid in ordered if lookup[cid]['file_path'] in pool]
    if {d['chunk_id'] for d in docs} != {cid for path in neworder for cid in ids[path]}:
        raise ValueError('Incomplete selected chunk inventory')
    na, nb = normalize(ab['a']), normalize(ab['b'])
    prior = {p: .5 * na[p] + .5 * nb[p] + .5 * ab['anchor'][p] for p in neworder}
    observed = metrics(neworder, new['ground_truth'])
    if any(observed[k] != new['metrics'][k] for k in new['metrics']):
        raise ValueError('AB metrics do not reproduce')
    return {'status': 'ok', 'query': old['query'], 'new_order': neworder,
            'documents': docs, 'packets': file_packets(docs)}, {
                'gold': new['ground_truth'], 'prior': prior, 'ab_metrics': observed, 'error': None}, ledger


def immutable_save(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError('Existing prepared artifact differs: ' + str(path))
    else:
        save(path, value)


def cohort_membership(samples, development, train, validation):
    full = {r['dataset_row']: r for r in samples}
    for row in train + validation:
        same_identity(row, full[row['dataset_row']])
    train_ids, dev_ids = {r['dataset_row'] for r in train}, {r['dataset_row'] for r in validation}
    if len(train_ids) != 333 or len(dev_ids) != 167 or train_ids & dev_ids or train_ids | dev_ids != development:
        raise ValueError('Teacher333/167 split differs from original500')
    seen_projects = {r['repository'] for r in train + validation}
    seen_queries = {r['query_sha256'] for r in train + validation}
    groups = {
        'all2294': samples,
        'development500': [r for r in samples if r['dataset_row'] in development],
        'teacher_train333': [r for r in samples if r['dataset_row'] in train_ids],
        'teacher_development167': [r for r in samples if r['dataset_row'] in dev_ids],
        'remaining1794': [r for r in samples if r['dataset_row'] not in development],
        'project_holdout77': [r for r in samples if r['repository'] not in seen_projects],
        'remaining_without_train_dev_query_overlap': [r for r in samples if r['dataset_row'] not in development
                                                      and r['query_sha256'] not in seen_queries],
        'remaining_train_dev_query_overlap': [r for r in samples if r['dataset_row'] not in development
                                             and r['query_sha256'] in seen_queries]}
    return {name: {'reports': len(rows), 'positions': [r['position'] for r in rows],
                   'dataset_rows': [r['dataset_row'] for r in rows]} for name, rows in groups.items()}


def prepare(out):
    cfg = read(CONFIG)
    baseline, baseline_sha = load_current()
    recall, abroot, oldroot, cache = [ROOT / cfg[k] for k in ('recall_run', 'baseline_run', 'old_c_run', 'cache500_run')]
    selection = read(ROOT / cfg['selection'])
    samples = selection['samples']
    if len(samples) != 2294 or [r['position'] for r in samples] != list(range(1, 2295)):
        raise ValueError('Expected full original2294 order')
    if selection != read(abroot / 'selection.json'):
        raise ValueError('FullAB and recall selections differ')
    if read(abroot / 'verification.json')['status'] != 'passed':
        raise ValueError('FullAB source has not passed verification')
    old_protocol = read(cache / 'protocol.json')
    cache_audit = read(cache / 'analysis/independent_audit.json')
    if cache_audit['status'] != 'passed' or cache_audit['reports'] != 500:
        raise ValueError('Cached500 incomplete/unverified')
    if cache_audit['protocol_sha256'] != sha256_file(cache / 'protocol.json'):
        raise ValueError('Cached500 protocol differs from audited protocol')
    for name, checksum in old_protocol['files_sha256'].items():
        if sha256_file(Path(name)) != checksum:
            raise ValueError('Frozen500 source/implementation changed: ' + name)
    cached_plan = checked(cache / 'plan.json', old_protocol['plan_sha256'])
    cache_by_row = {r['dataset_row']: r for r in cached_plan}
    development = set(selection['development_rows'])
    if len(development) != 500 or development != set(cache_by_row):
        raise ValueError('Original500 mapping differs')
    teacher_files = [ROOT / cfg['teacher_dataset'] / 'data' / (name + '.json') for name in ('train', 'validation')]
    cohorts = cohort_membership(samples, development, read(teacher_files[0]), read(teacher_files[1]))
    scorer_cfg = read(ROOT / cfg['reranker_config'])
    if scorer_cfg != old_protocol['reranker']:
        raise ValueError('Frozen C settings differ')
    for key in ('chunk_max_tokens', 'joint_max_tokens', 'packet_weight', 'prior_weight', 'head'):
        if cfg[key] != old_protocol['config'][key]:
            raise ValueError('Cached500 scoring protocol changed: ' + key)
    for arm, spec in cfg['arms'].items():
        if {k: v for k, v in spec.items() if k != 'physical_gpu'} != old_protocol['config']['arms'][arm]:
            raise ValueError('Cached500 arm settings changed')
    indexes = {key: {r['dataset_row']: r for r in read(path)} for key, path in [
        ('a', recall / 'S0/samples.json'), ('b', recall / 'H0/samples.json'),
        ('old', oldroot / 'FULL/samples.json'), ('new', abroot / 'samples.json')]}
    if any(len(rows) != 2294 for rows in indexes.values()):
        raise ValueError('Incomplete source corpus')
    checkpoint_path = abroot / 'source_checkpoints.json'
    source_checkpoints = read(checkpoint_path)
    prefix = 'Instruct: ' + read(recall / 'protocol.json')['semantic']['query_instruction'] + '\nQuery: '
    source_files = [CONFIG, ROOT / cfg['selection'], ROOT / cfg['reranker_config'], checkpoint_path,
                    ROOT / 'configs/baselines/current.json', ROOT / 'configs/baselines/ab_structure_v1.json',
                    recall / 'S0/samples.json', recall / 'H0/samples.json', recall / 'protocol.json',
                    abroot / 'samples.json', abroot / 'verification.json', oldroot / 'FULL/samples.json',
                    oldroot / 'protocol.json', cache / 'protocol.json', cache / 'plan.json',
                    cache / 'analysis/independent_audit.json', cache / 'analysis/summary.json']
    code_files = [Path(__file__), ROOT / 'scripts/experiments/run_reranker_capacity500.py',
                  ROOT / 'scripts/experiments/run_ab_structure_c500.py', ROOT / 'scripts/retrieval/run_current_baseline.py',
                  *[ROOT / 'src/bug_localization' / (name + '.py') for name in
                    ('reranking', 'sharded_reranking', 'evidence_packets', 'lightweight_hypothesis', 'bm25', 'batch', 'snapshot')]]
    source_files += teacher_files + [cache / 'arms' / arm / 'model.json' for arm in cfg['arms']]
    state = {'config': cfg, 'baseline_config_sha256': baseline_sha,
             'files_sha256': {str(p.resolve()): sha256_file(p) for p in source_files + code_files}}
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        immutable_save(out / 'preparation_state.json', state)
        plan = []
        totals = {'chunks': 0, 'packets': 0, 'scored_joint_packets_per_arm': 0}
        for sample in samples:
            pos, rowid = sample['position'], sample['dataset_row']
            record_path = out / 'prepared_records' / f'{pos:04d}.json'
            if record_path.exists():
                entry = read(record_path)
                same_identity(sample, entry, IDENTITY)
                inp = checked(out / entry['input_file'], entry['input_sha256'])
                feat = checked(out / entry['feature_file'], entry['feature_sha256'])
            else:
                content, feature, ledger = source_case(sample, cfg, indexes, baseline, prefix, source_checkpoints)
                partition = 'development500' if rowid in development else 'remaining1794'
                inp = {**sample, 'partition': partition, **content}
                feat = {**sample, 'partition': partition, 'status': content['status'], **feature}
                cached = cache_by_row.get(rowid)
                if cached:
                    old_inp = checked(cache / cached['input_file'], cached['input_sha256'])
                    old_feat = checked(cache / cached['feature_file'], cached['feature_sha256'])
                    agree_cache_inputs(inp, feat, old_inp, old_feat)
                    ledger.update({str((cache / cached['input_file']).resolve()): cached['input_sha256'],
                                   str((cache / cached['feature_file']).resolve()): cached['feature_sha256']})
                ip, fp = out / 'inputs' / f'{pos:04d}.json', out / 'features' / f'{pos:04d}.json'
                immutable_save(ip, inp); immutable_save(fp, feat)
                entry = {**sample, 'partition': partition, 'status': content['status'],
                         'cache_position': cached['position'] if cached else None,
                         'input_file': str(ip.relative_to(out)), 'input_sha256': sha256_file(ip),
                         'feature_file': str(fp.relative_to(out)), 'feature_sha256': sha256_file(fp),
                         'source_hashes': ledger}
                immutable_save(record_path, entry)
            plan.append(entry)
            totals['chunks'] += len(inp['documents']); totals['packets'] += len(inp['packets'])
            totals['scored_joint_packets_per_arm'] += min(10, len(inp['new_order']))
            if pos % 50 == 0 or pos == 2294:
                save(out / 'status.json', {'stage': 'preparing', 'prepared': pos, 'total': 2294, 'updated_unix': time.time()})
                print('prepared', pos, '/2294', flush=True)
        if [r['position'] for r in plan if r['status'] != 'ok'] != [1274]:
            raise ValueError('Full corpus failure set changed')
        immutable_save(out / 'selection.json', selection)
        immutable_save(out / 'plan.json', plan)
        immutable_save(out / 'cohort_membership.json', cohorts)
        protocol = {'config': cfg, 'reranker': scorer_cfg, 'model_files_sha256': {
                        a: old_protocol['model_files_sha256'][a] for a in cfg['arms']},
                    'download_metadata': {a: old_protocol['download_metadata'][a] for a in cfg['arms']},
                    'files_sha256': state['files_sha256'], 'selection_sha256': sha256_file(out / 'selection.json'),
                    'plan_sha256': sha256_file(out / 'plan.json'),
                    'cohort_membership_sha256': sha256_file(out / 'cohort_membership.json'),
                    'preparation_state_sha256': sha256_file(out / 'preparation_state.json'),
                    'cache500_protocol_sha256': sha256_file(cache / 'protocol.json')}
        immutable_save(out / 'protocol.json', protocol)
        protocol_sha = sha256_file(out / 'protocol.json')
        for arm in cfg['arms']:
            folder = out / 'arms' / arm
            identity = read(cache / 'arms' / arm / 'model.json')
            if identity['files_sha256'] != protocol['model_files_sha256'][arm]:
                raise ValueError('Cache model identity differs')
            immutable_save(folder / 'model.json', identity)
            model_sha = sha256_file(folder / 'model.json')
            if model_sha != sha256_file(cache / 'arms' / arm / 'model.json'):
                raise ValueError('Serialized cache model identity changed')
            for entry in (p for p in plan if p['cache_position'] is not None):
                cached = cache_by_row[entry['dataset_row']]
                src = cache / 'arms' / arm / 'cases' / f"{cached['position']:03d}.json"
                source_sha = cache_audit['checkpoint_sha256'][str(src.relative_to(cache))]
                original = checked(src, source_sha)
                if original['input_sha256'] != cached['input_sha256'] or original['feature_sha256'] != cached['feature_sha256']:
                    raise ValueError('Cached checkpoint input provenance differs')
                if original['protocol_sha256'] != protocol['cache500_protocol_sha256'] or original['model_identity_sha256'] != model_sha:
                    raise ValueError('Cached checkpoint model/protocol differs')
                same_identity(original, entry)
                inp = checked(out / entry['input_file'], entry['input_sha256'])
                feat = checked(out / entry['feature_file'], entry['feature_sha256'])
                orders = rank_scores(inp['new_order'], original['chunk_scores'], original['joint_scores'], feat['prior']) if inp['status'] == 'ok' else {k: [] for k in ('AB', 'Max', 'ABC')}
                if orders != original['orders'] or {k: metrics(v, feat['gold']) for k, v in orders.items()} != original['metrics']:
                    raise ValueError('Cached scores no longer reproduce')
                origin = {'result_path': str(src.resolve()), 'result_sha256': source_sha,
                          **{k: original[k] for k in ('input_sha256', 'feature_sha256', 'protocol_sha256', 'model_identity_sha256')},
                          'source_position': original['position']}
                result = {**original, **{k: entry[k] for k in IDENTITY}, 'partition': entry['partition'],
                          'input_sha256': entry['input_sha256'], 'feature_sha256': entry['feature_sha256'],
                          'protocol_sha256': protocol_sha, 'reused_from500': True, 'cache_origin': origin}
                path = folder / 'cases' / f"{entry['position']:04d}.json"
                immutable_save(path, result)
                immutable_save(folder / 'records' / path.name, {'path': str(path.relative_to(folder)), 'sha256': sha256_file(path)})
            save(folder / 'progress.json', {'arm': arm, 'stage': 'prepared', 'processed': 500, 'cached500': 500,
                                           'fresh': 0, 'total': 2294, 'updated_unix': time.time()})
        save(out / 'preparation.json', {'reports': 2294, 'cached_reports_per_arm': 500, 'fresh_reports_per_arm': 1794,
                                      'failed_positions': [1274], 'cache_input_equivalence': 'passed', **totals})
        save(out / 'status.json', {'stage': 'prepared', 'prepared': 2294, 'cached_per_arm': 500, 'updated_unix': time.time()})
        print('prepared and imported verified500 for each arm', flush=True)


def verify(out):
    protocol = read(out / 'protocol.json')
    for name, checksum in protocol['files_sha256'].items():
        if sha256_file(Path(name)) != checksum:
            raise ValueError('Frozen metadata/implementation changed: ' + name)
    for name in ('selection', 'plan', 'preparation_state', 'cohort_membership'):
        checked(out / (name + '.json'), protocol[name + '_sha256'])
    return protocol


def worker(out, arm, device='cuda:0', limit=None):
    import torch
    torch.set_num_threads(4)
    protocol = verify(out); cfg = protocol['config']; spec = cfg['arms'][arm]
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(spec['physical_gpu']):
        raise ValueError('Unexpected physical GPU visibility')
    if limit is not None and limit < 1:
        raise ValueError('limit must be positive')
    plans = read(out / 'plan.json'); folder = out / 'arms' / arm
    with (folder / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        loading_start = time.perf_counter()
        scorer = ShardedLocalReranker(ROOT, {**protocol['reranker'], 'model_path': spec['model_path'],
                         'device': device, 'batch_size': spec['chunk_batch_size'], 'max_tokens': cfg['chunk_max_tokens']})
        model_path = folder / 'model.json'
        if scorer.identity != read(model_path) or scorer.identity['files_sha256'] != protocol['model_files_sha256'][arm]:
            raise ValueError('Frozen cached/current model identity differs')
        model_sha, protocol_sha = sha256_file(model_path), sha256_file(out / 'protocol.json')
        save(folder / 'worker.json', {'pid': os.getpid(), 'arm': arm, 'device': device, 'physical_gpu': spec['physical_gpu'],
                                     'loading_seconds': time.perf_counter()-loading_start, 'started_unix': time.time()})
        done, fresh_session, cached, fresh = 0, 0, 0, 0
        # Validate all imported/resumed checkpoints first, then score new reports in corpus order.
        pending = []
        for entry in plans:
            record = folder / 'records' / f"{entry['position']:04d}.json"
            if not record.exists():
                if entry['cache_position'] is not None:
                    raise ValueError('Missing imported500 checkpoint')
                pending.append(entry); continue
            rec = read(record); target = folder / 'cases' / record.name
            if folder / rec['path'] != target:
                raise ValueError('Checkpoint path changed')
            case = checked(target, rec['sha256']); same_identity(case, entry, IDENTITY)
            expected = {'arm': arm, 'status': entry['status'], 'partition': entry['partition'],
                        'input_sha256': entry['input_sha256'], 'feature_sha256': entry['feature_sha256'],
                        'protocol_sha256': protocol_sha, 'model_identity_sha256': model_sha,
                        'reused_from500': entry['cache_position'] is not None}
            if any(case.get(k) != v for k, v in expected.items()):
                raise ValueError('Checkpoint provenance changed')
            done += 1; cached += int(case['reused_from500']); fresh += int(not case['reused_from500'])
        def progress(stage, pos=None):
            save(folder / 'progress.json', {'arm': arm, 'stage': stage, 'processed': done, 'cached500': cached,
                    'fresh': fresh, 'new_this_session': fresh_session, 'total': 2294, 'position': pos,
                    'updated_unix': time.time()})
        progress('running')
        for entry in pending:
            inp = checked(out / entry['input_file'], entry['input_sha256'])
            chunks, joint = [], []
            timing = {'chunk_seconds': 0., 'joint_seconds': 0., 'scoring_seconds': 0.}
            peaks = {'peak_allocated_mib': 0., 'peak_reserved_mib': 0.}
            if inp['status'] != 'ok':
                raise ValueError('All fresh1794 must have valid upstream inputs')
            torch.cuda.reset_peak_memory_stats(scorer.model.device)
            for phase, docs, batch, budget in [('chunk', inp['documents'], spec['chunk_batch_size'], cfg['chunk_max_tokens']),
                                               ('joint', inp['packets'], spec['joint_batch_size'], cfg['joint_max_tokens'])]:
                if phase == 'joint':
                    base, _ = max_order(inp['new_order'], chunks)
                    head = set(base[:cfg['head']]); docs = [p for p in docs if p['file_path'] in head]
                scorer.config.update(batch_size=batch, max_tokens=budget)
                torch.cuda.synchronize(scorer.model.device); start = time.perf_counter()
                values = scorer.score(inp['query'], [d['embedding_text' if phase == 'chunk' else 'document'] for d in docs])
                torch.cuda.synchronize(scorer.model.device)
                timing[phase+'_seconds'] = time.perf_counter()-start
                if len(values) != len(docs):
                    raise ValueError('Incomplete scores')
                if phase == 'chunk':
                    chunks = [{k: d[k] for k in ('chunk_id', 'file_path')} | v for d, v in zip(docs, values)]
                else:
                    joint = [{'file_path': d['file_path'], **v} for d, v in zip(docs, values)]
            timing['scoring_seconds'] = timing['chunk_seconds'] + timing['joint_seconds']
            peaks = {'peak_allocated_mib': torch.cuda.max_memory_allocated(scorer.model.device)/2**20,
                     'peak_reserved_mib': torch.cuda.max_memory_reserved(scorer.model.device)/2**20}
            feat = checked(out / entry['feature_file'], entry['feature_sha256'])
            orders = rank_scores(inp['new_order'], chunks, joint, feat['prior'], cfg['packet_weight'], cfg['prior_weight'], cfg['head'])
            result = {**{k: entry[k] for k in IDENTITY}, 'arm': arm, 'status': inp['status'], 'partition': entry['partition'],
                      'input_sha256': entry['input_sha256'], 'feature_sha256': entry['feature_sha256'],
                      'protocol_sha256': protocol_sha, 'model_identity_sha256': model_sha,
                      'reused_from500': False, 'cache_origin': None, 'chunk_scores': chunks, 'joint_scores': joint,
                      'orders': orders, 'metrics': {k: metrics(v, feat['gold']) for k, v in orders.items()}, 'timing': timing, **peaks}
            target = folder / 'cases' / f"{entry['position']:04d}.json"
            save(target, result); save(folder / 'records' / target.name, {'path': str(target.relative_to(folder)), 'sha256': sha256_file(target)})
            done += 1; fresh += 1; fresh_session += 1
            progress('running', entry['position'])
            print(f'{arm} {done}/2294 cached={cached} fresh={fresh}', flush=True)
            if limit is not None and fresh_session >= limit:
                progress('partial', entry['position']); return
        if done != 2294 or cached != 500 or fresh != 1794:
            raise ValueError('Incomplete final checkpoint inventory')
        progress('completed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'verify', 'worker'])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--arm', choices=['4B', '8B'])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--limit', type=int, help='Maximum newly inferred reports, excluding verified cache/checkpoint reuse')
    args = parser.parse_args(); out = (ROOT / (args.output or read(CONFIG)['output'])).resolve()
    try:
        if args.command == 'prepare': prepare(out)
        elif args.command == 'verify': verify(out); print('verified', flush=True)
        else:
            if args.arm is None: parser.error('worker requires --arm')
            worker(out, args.arm, args.device, args.limit)
    except Exception:
        error = {'command': args.command, 'arm': args.arm, 'error': traceback.format_exc(), 'time': time.time()}
        save(out / ('arms/' + args.arm if args.arm else '') / 'error.json', error)
        raise


if __name__ == '__main__':
    main()
