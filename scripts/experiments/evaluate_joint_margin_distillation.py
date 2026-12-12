"""Evaluate a joint-only adapter on each seed's frozen Max head and scores."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from bug_localization.bm25 import ranking_metrics
from bug_localization.evidence_packets import file_packets
from bug_localization.snapshot import sha256_file
from evaluate_max_margin_distillation import student_fingerprint

DEFAULT = ROOT / 'results/joint_margin_distillation/20261204_v1'
METRICS = {'Top1': 'top_1', 'Top5': 'top_5', 'Top10': 'top_10',
           'MAP@10': 'average_precision_at_k', 'MRR@10': 'reciprocal_rank_at_k',
           'Recall@10': 'recall_at_k'}
IDENTITY = ('id', 'position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'status', 'gold')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(',', ':')).encode()).hexdigest()


def checked(path, expected):
    require(sha256_file(Path(path)) == expected, 'Frozen file changed: ' + str(path))
    return read(path)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def seed_number(seed):
    return int(str(seed).removeprefix('seed'))


def packet_hash(query, packet):
    return hashlib.sha256(json.dumps({'query': query, 'packet': packet}, sort_keys=True).encode()).hexdigest()


def metric_values(order, gold):
    require(bool(gold), 'Missing report gold files')
    raw = ranking_metrics(order, gold, 10)
    return {name: raw[key] for name, key in METRICS.items()}


def fused_order(row, joint):
    maximum, head = row['max_order'], row['head']
    require(head == maximum[:10] and set(joint) == set(head), 'Joint scores must exactly cover the fixed head')
    require(len(maximum) == len(set(maximum)) and set(row['max_scores']) == set(maximum)
            and set(row['prior']) == set(maximum), 'Fixed candidate inventory differs')
    require(all(math.isfinite(v) for values in (row['max_scores'], row['prior'], joint)
                for v in values.values()), 'Nonfinite fusion score')
    return sorted(head, key=lambda p: -(.75 * row['max_scores'][p] + .25 * joint[p] +
                                       4 * row['prior'][p])) + maximum[10:]


def load_row(row, seed):
    """Verify frozen Max evidence and reconstruct each canonical joint document."""
    require(row['fixed_max_seed'] == seed_number(seed), 'Row belongs to another fixed Max seed')
    require(row['split'] in ('train', 'validation', 'test'), 'Unknown frozen split')
    if row['split'] == 'test':
        require(row.get('joint_hard') is None and not row.get('teacher_joint_scores')
                and not row.get('teacher_final_order') and not row.get('pairs'),
                'Test rows must not contain joint-teacher selection labels')
    inp = checked(row['input_file'], row['input_sha256'])
    require(inp['status'] == row['status'], 'Report/input status differs')
    for key in ('dataset_row', 'repository', 'issue_id', 'before_fix_sha'):
        require(key not in inp or inp[key] == row[key], 'Report/input identity differs: ' + key)
    source = checked(row['max_source_case_file'], row['max_source_case_sha256'])
    manifest = checked(row['max_source_manifest_file'], row['max_source_manifest_sha256'])
    require(all(source[k] == row[k] for k in IDENTITY), 'Fixed Max report identity differs')
    require(manifest['student_sha256'] == row['fixed_max_student_sha256']
            and digest(manifest) == row['max_source_manifest_digest'] == source['manifest_sha256'],
            'Fixed Max model or manifest identity differs')
    require(source['input_sha256'] == row['input_sha256'] and source['prior'] == row['prior'],
            'Fixed Max input or prior differs')
    require(source['max_scores'] == row['max_scores'] and source['orders']['Max'] == row['max_order']
            and source['orders']['C'] == row['baseline_final_order'], 'Fixed Max or baseline order changed')
    require(row['head'] == row['max_order'][:10], 'Fixed Max head changed')
    baseline = {s['file_path']: s['score'] for s in source['joint_scores']}
    require(len(baseline) == len(source['joint_scores']) and baseline == row['baseline_joint_scores'],
            'Current baseline joint scores differ from the source')
    require(fused_order(row, baseline) == row['baseline_final_order'], 'Current baseline fusion differs')
    if row['status'] != 'ok':
        require(not row['head'] and not row['max_order'] and not row['paths'] and not source['chunk_scores']
                and not inp.get('documents') and not inp.get('packets'), 'Failed report must stay empty')
        return inp, {}
    require(inp['new_order'] == row['paths'] and set(row['paths']) == set(row['max_order']),
            'AB candidate pool differs from the frozen Max pool')
    docs = {d['chunk_id']: d for d in inp['documents']}
    chunks = {c['chunk_id']: c for c in source['chunk_scores']}
    require(len(docs) == len(inp['documents']) and len(chunks) == len(source['chunk_scores'])
            and docs.keys() == chunks.keys(), 'Fixed Max chunk inventory differs')
    maximum = {}
    for cid, chunk in chunks.items():
        require(chunk['file_path'] == docs[cid]['file_path'] and math.isfinite(chunk['score'])
                and 0 < chunk['input_tokens'] <= 1536, 'Invalid frozen Max chunk score')
        path = chunk['file_path']
        maximum[path] = max(maximum.get(path, -math.inf), chunk['score'])
    require(maximum == row['max_scores'] and sorted(row['paths'], key=lambda p: -maximum[p]) == row['max_order'],
            'Frozen Max scores or stable ordering differ')
    canonical = file_packets(inp['documents'])
    packets = {p['file_path']: p for p in canonical}
    require(len(packets) == len(inp['packets']) and packets == {p['file_path']: p for p in inp['packets']},
            'Canonical joint packets differ from the frozen chunks')
    for value in source['joint_scores']:
        require(value['packet_sha256'] == packet_hash(inp['query'], packets[value['file_path']]),
                'Baseline joint packet identity differs')
    return inp, packets


def validate_test_selection(output, adapter, seed, rows):
    output, seed = Path(output), seed_number(seed)
    path = output / 'selection_locked.json'
    require(path.exists(), 'Test evaluation requires a frozen selection')
    selection = read(path)
    require(selection['protocol_sha256'] == sha256_file(output / 'protocol.json'),
            'Test selection belongs to another protocol')
    candidates = [m for m in selection['models'] if seed_number(m['seed']) == seed]
    require(len(candidates) == 1 and adapter is not None, 'Test requires the selected adapter for this seed')
    model = candidates[0]
    adapter = Path(adapter).resolve()
    selected = Path(model['adapter_path'])
    selected = selected if selected.is_absolute() else output / selected
    require(selected.resolve() == adapter and sha256_file(adapter / 'adapter.safetensors') == model['adapter_sha256'],
            'Requested test adapter is not the frozen selected checkpoint')
    require(all(r['split'] == 'test' and r['fixed_max_seed'] == seed
                and r['fixed_max_student_sha256'] == model['fixed_max_student_sha256']
                and r['fixed_max_source_selection_sha256'] == model['fixed_max_source_selection_sha256']
                for r in rows), 'Test adapter and fixed Max seed identity differ')
    return model


def verify_loaded_adapter(rr, adapter):
    import torch
    from safetensors.torch import load_file
    from train_c_lora import adapter_params
    actual, saved = adapter_params(rr.model), load_file(str(Path(adapter) / 'adapter.safetensors'))
    require(actual.keys() == saved.keys() and bool(saved), 'Loaded adapter parameter inventory differs')
    require(all(torch.equal(p.detach().cpu(), saved[k]) for k, p in actual.items()),
            'Loaded adapter tensors differ from the selected test checkpoint')


def summarize(cases):
    n = len(cases)
    methods = {name: {m: sum(c['metrics'][name][m] for c in cases) / n if n else None for m in METRICS}
               for name in ('Max', 'C')}
    baseline = {name: {m: sum(c['baseline_metrics'][name][m] for c in cases) / n if n else None for m in METRICS}
                for name in ('Max', 'C')}
    corrected = [c['id'] for c in cases if c['metrics']['C']['Top1'] > c['baseline_metrics']['C']['Top1']]
    regressed = [c['id'] for c in cases if c['metrics']['C']['Top1'] < c['baseline_metrics']['C']['Top1']]
    paired = {'corrected': len(corrected), 'regressed': len(regressed), 'net': len(corrected) - len(regressed),
              'corrected_ids': corrected, 'regressed_ids': regressed}
    return {'reports': n, 'successful': sum(c['status'] == 'ok' for c in cases),
            'methods': methods, 'baseline_methods': baseline,
            'top1_hits': {k: sum(c['metrics'][k]['Top1'] for c in cases) for k in methods},
            'baseline_top1_hits': {k: sum(c['baseline_metrics'][k]['Top1'] for c in cases) for k in methods},
            'delta': {m: methods['C'][m] - baseline['C'][m] if n else None for m in METRICS},
            'paired_Top1': paired, 'transitions': {'C': paired}}


def groups(cases, split):
    result = {name: summarize([c for c in cases if bool(c['max_hard']) == hard])
              for name, hard in (('old_max_hard', True), ('old_max_ordinary', False))}
    if split != 'test':
        result.update({name: summarize([c for c in cases if bool(c['joint_hard']) == hard])
                       for name, hard in (('joint_hard', True), ('joint_ordinary', False))})
    return result


def audit_case(case, row, manifest_digest, packets, query):
    require(all(case[k] == row[k] for k in IDENTITY), 'Evaluation report identity differs')
    require(case['manifest_sha256'] == manifest_digest and case['row_sha256'] == digest(row),
            'Existing evaluation case belongs to another protocol')
    require(case['input_sha256'] == row['input_sha256'] and case['fixed_max_seed'] == row['fixed_max_seed']
            and case['fixed_max_student_sha256'] == row['fixed_max_student_sha256'], 'Case fixed Max identity differs')
    require(case['max_scores'] == row['max_scores'] and case['prior'] == row['prior'],
            'Case changed frozen Max scores or prior')
    values = {v['file_path']: v for v in case['joint_scores']}
    require(len(values) == len(case['joint_scores']) and set(values) == set(row['head']),
            'Joint model scored a different file inventory')
    for path, value in values.items():
        require(math.isfinite(value['score']) and 0 <= value['probability'] <= 1
                and isinstance(value['input_tokens'], int) and 0 < value['input_tokens'] <= 4096,
                'Invalid joint score or token budget')
        require(value['packet_sha256'] == packet_hash(query, packets[path]), 'Joint packet hash differs')
    order = fused_order(row, {p: v['score'] for p, v in values.items()})
    require(case['orders'] == {'Max': row['max_order'], 'C': order}
            and case['baseline_orders'] == {'Max': row['max_order'], 'C': row['baseline_final_order']},
            'Stored current or baseline ordering differs')
    for key, orders in [('metrics', case['orders']), ('baseline_metrics', case['baseline_orders'])]:
        require(case[key] == {k: metric_values(v, row['gold']) for k, v in orders.items()},
                'Saved evaluation metrics differ')
    for metric in ('Top10', 'Recall@10'):
        require(case['metrics']['C'][metric] == case['metrics']['Max'][metric] == case['baseline_metrics']['C'][metric],
                'Fixed head membership metric changed')
    require(case['max_hard'] == row['max_hard'] and case['joint_hard'] == row.get('joint_hard'),
            'Case grouping differs')


def evaluate(rr, rows, out, label, device, config, seed):
    """Persist raw fixed-head scores; resume only the identical model and inputs."""
    rows, out, seed = list(rows), Path(out), seed_number(seed)
    label_path = Path(label)
    require(label_path.parts and not label_path.is_absolute() and '..' not in label_path.parts,
            'Evaluation label must be a safe relative path')
    require(rows and len({r['id'] for r in rows}) == len(rows)
            and len({r['position'] for r in rows}) == len(rows), 'Empty or duplicate evaluation reports')
    splits = {r['split'] for r in rows}
    require(len(splits) == 1, 'Evaluation cannot mix splits')
    split = next(iter(splits))
    require(len({r['fixed_max_student_sha256'] for r in rows}) == 1
            and len({r['fixed_max_source_selection_sha256'] for r in rows}) == 1
            and all(r['fixed_max_seed'] == seed for r in rows), 'Evaluation mixed fixed Max models')
    adapter_path = getattr(rr, '_joint_adapter_path', None)
    test_model = None
    if split == 'test':
        test_model = validate_test_selection(out, adapter_path, seed, rows)
        verify_loaded_adapter(rr, adapter_path)
    cfg = dict(config)
    require(cfg.get('head', 10) == 10 and cfg.get('packet_weight', .25) == .25
            and cfg.get('prior_weight', 4.) == 4. and cfg.get('joint_max_tokens', 4096) == 4096,
            'The experiment fixes head10 and .75z+.25u+4p with4096 joint tokens')
    require(Path(rr.config['model_path']).name == 'Qwen3-Reranker-0.6B', 'Joint student must use original0.6B')
    require(cfg.get('instruction', rr.config['instruction']) == rr.config['instruction'], 'Joint instruction differs')
    cfg['instruction'] = rr.config['instruction']
    protocol_file = out / 'protocol.json'
    fingerprint = student_fingerprint(rr)
    if test_model and test_model.get('joint_student_sha256'):
        require(fingerprint == test_model['joint_student_sha256'], 'Loaded test model fingerprint differs from selection')
    manifest = {'label': label, 'seed': seed, 'split': split,
                'student_sha256': fingerprint, 'rows_sha256': digest(rows),
                'config_sha256': digest(cfg), 'model_identity_sha256': digest(rr.identity),
                'fixed_max_student_sha256': rows[0]['fixed_max_student_sha256'],
                'fixed_max_source_selection_sha256': rows[0]['fixed_max_source_selection_sha256'],
                'protocol_sha256': sha256_file(protocol_file) if protocol_file.exists() else None,
                'evaluator_sha256': sha256_file(Path(__file__)),
                'scorer_sha256': sha256_file(ROOT / 'src/bug_localization/reranking.py'),
                'formula': '.75z+.25u+4p', 'head': 10, 'joint_max_tokens': 4096,
                'adapter_sha256': test_model['adapter_sha256'] if test_model else None,
                'selection_sha256': sha256_file(out / 'selection_locked.json') if split == 'test' else None}
    folder = out / 'evaluations' / label_path
    with locked(folder / 'evaluation.lock'):
        manifest_file = folder / 'manifest.json'
        require(not manifest_file.exists() or read(manifest_file) == manifest,
                'Evaluation label belongs to another model, rows or protocol')
        save(manifest_file, manifest)
        manifest_digest = digest(manifest)
        start_file = folder / 'started.json'
        if not start_file.exists():
            save(start_file, {'started_unix': time.time(), 'manifest_sha256': manifest_digest})
        require(read(start_file)['manifest_sha256'] == manifest_digest, 'Evaluation start record changed')
        original_config, was_training = dict(rr.config), rr.model.training
        rr.model.eval()
        rr.config.update(max_tokens=4096, batch_size=cfg.get('joint_batch_size', 8))
        cases, started = [], time.monotonic()
        try:
            for row in rows:
                inp, packets = load_row(row, seed)
                target = folder / 'cases' / f"{row['position']:04d}.json"
                if target.exists() and target.with_suffix('.sha256').exists():
                    case = checked(target, target.with_suffix('.sha256').read_text().strip())
                else:
                    before = time.monotonic()
                    values = rr.score(inp['query'], [packets[p]['document'] for p in row['head']]) if row['head'] else []
                    require(len(values) == len(row['head']), 'Incomplete joint head scores')
                    scores = [{**v, 'file_path': p, 'packet_sha256': packet_hash(inp['query'], packets[p])}
                              for p, v in zip(row['head'], values, strict=True)]
                    order = fused_order(row, {v['file_path']: v['score'] for v in scores})
                    orders = {'Max': row['max_order'], 'C': order}
                    baseline_orders = {'Max': row['max_order'], 'C': row['baseline_final_order']}
                    case = {k: row[k] for k in IDENTITY}
                    case.update(manifest_sha256=manifest_digest, row_sha256=digest(row), input_sha256=row['input_sha256'],
                                fixed_max_seed=seed, fixed_max_student_sha256=row['fixed_max_student_sha256'],
                                max_hard=row['max_hard'], joint_hard=row.get('joint_hard'),
                                max_scores=row['max_scores'], prior=row['prior'], joint_scores=scores,
                                orders=orders, baseline_orders=baseline_orders,
                                metrics={k: metric_values(v, row['gold']) for k, v in orders.items()},
                                baseline_metrics={k: metric_values(v, row['gold']) for k, v in baseline_orders.items()},
                                elapsed_seconds=time.monotonic() - before)
                    audit_case(case, row, manifest_digest, packets, inp.get('query', ''))
                    save(target, case)
                    target.with_suffix('.sha256').write_text(sha256_file(target) + '\n')
                audit_case(case, row, manifest_digest, packets, inp.get('query', ''))
                cases.append(case)
                if len(cases) % 25 == 0 or len(cases) == len(rows):
                    save(folder / 'progress.json', {'label': label, 'processed': len(cases), 'total': len(rows),
                                                   'updated_unix': time.time()})
                    print(f'evaluation {label}: {len(cases)}/{len(rows)}', flush=True)
            summary = {**summarize(cases), 'status': 'completed', 'label': label, 'seed': seed, 'split': split,
                       'manifest_sha256': manifest_digest, 'student_sha256': manifest['student_sha256'],
                       'fixed_max_student_sha256': manifest['fixed_max_student_sha256'],
                       'groups': groups(cases, split), 'elapsed_seconds': time.monotonic() - started}
            save(folder / 'summary.json', summary)
            return summary
        finally:
            rr.config = original_config
            rr.model.train(was_training)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    parser.add_argument('--seed', required=True)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--label', required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    seed = seed_number(args.seed)
    from train_joint_margin_distillation import load_model, verify
    protocol = verify(args.output)
    rows = read(args.output / 'data' / f'seed{seed}' / (args.split + '.json'))
    if args.split == 'test':
        validate_test_selection(args.output, args.adapter, seed, rows)
    rr = load_model(args.output, args.device)
    if args.adapter:
        from train_c_lora import load_adapter
        load_adapter(rr, args.adapter)
        rr._joint_adapter_path = str(args.adapter.resolve())
    result = evaluate(rr, rows, args.output, args.label, args.device, protocol['config'], seed)
    print(json.dumps(result['methods'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
